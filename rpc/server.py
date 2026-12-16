import json
import logging
import os
import shutil
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import rpyc
from rpyc.utils.server import ThreadedServer

from registry import ModelSpec, find_model_by_method, load_manifest, resolve_path

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('inference-server')

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_IN = BASE_DIR / 'rpc' / 'data' / 'in'
DATA_OUT = BASE_DIR / 'rpc' / 'data' / 'out'
PORT = 18812
MAX_PAYLOAD_BYTES = 512 * 1024 * 1024
MAX_TEXT_CHARS = 10000
MAX_SECONDS = {'medium': 380, 'sm-music': 120, 'sm-sfx': 120}
DITS = ('medium', 'sm-music', 'sm-sfx')
DECODERS = ('same-s', 'same-l')
PRECISIONS = ('fp32', 'w8a8')
TASKS = ('transcribe', 'translate')
WHISPERX_SIZES = ('tiny', 'base', 'small', 'medium', 'large-v3', 'turbo')
COMPUTE_TYPES = ('int8', 'int16', 'int8_float32', 'float32')
DEPTH_MODELS = ('small', 'base', 'large', 'metric-indoor-small', 'metric-indoor-base', 'metric-indoor-large', 'metric-outdoor-small', 'metric-outdoor-base', 'metric-outdoor-large')
REMBG_MODELS = (
    'bria-rmbg', 'birefnet-cod', 'birefnet-dis', 'birefnet-general',
    'birefnet-general-fp16', 'birefnet-general-lite', 'birefnet-hrsod',
    'birefnet-massive', 'birefnet-portrait', 'isnet-anime', 'isnet-general-use',
    'sam', 'silueta', 'u2net', 'u2net_cloth_seg', 'u2net_human_seg', 'u2netp',
)
MAX_BATCH_TEXTS = 32
MAX_LORAS = 4
DEVICES = ('cpu', 'cuda')
CODET5_VOCAB_SIZE = 32100
FREDT5_VOCAB_SIZE = 50364
QUESTION_TYPES = ('choice', 'score', 'noul')
RUBERT_STS_EMBEDDING_DIM = 312

JOB_SLOT = threading.Semaphore(1)


def validate_payload(data: bytes) -> bytes:
    payload = bytes(data)
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError(f'payload exceeds {MAX_PAYLOAD_BYTES} bytes')
    return payload


def validate_text(text: str) -> str:
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f'text exceeds {MAX_TEXT_CHARS} characters')
    return text


def validate_optional_text(text: str | None) -> str | None:
    if text is None:
        return None
    return validate_text(str(text))


def validate_optional_str(value: str | None, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f'{name} must be a str')
    return validate_text(value)


def validate_choice(value: str, allowed: tuple[str, ...], name: str) -> str:
    if value not in allowed:
        raise ValueError(f'{name} must be one of {list(allowed)}')
    return value


def validate_range(value: float, low: float, high: float, name: str) -> float:
    if not low <= value <= high:
        raise ValueError(f'{name} must be between {low} and {high}')
    return value


def validate_bool(value: bool, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f'{name} must be a bool')
    return value


def validate_int(value: int, low: int, high: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'{name} must be an int')
    return int(validate_range(value, low, high, name))


def validate_float(value: float, low: float, high: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a float')
    return float(validate_range(value, low, high, name))


def validate_bad_words_ids(value: str | None, max_token_id: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError('bad_words_ids must be a str')
    validate_text(value)
    if not value:
        raise ValueError('bad_words_ids must not be empty')
    for group in value.split(';'):
        for part in group.split(','):
            if not part.isascii() or not part.isdigit():
                raise ValueError('bad_words_ids must be "id1,id2;id3,id4" with decimal token ids')
            validate_range(int(part), 0, max_token_id, 'bad_words_ids')
    return value


def validate_questions(value: str) -> dict:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        raise ValueError('questions must be valid JSON') from None
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError('questions must be a non-empty JSON object')
    for name, question in parsed.items():
        if not isinstance(question, dict):
            raise ValueError(f'question {name!r} must be a JSON object')
        kind = question.get('type')
        if kind not in QUESTION_TYPES:
            raise ValueError(f'question {name!r} type must be one of {list(QUESTION_TYPES)}')
        instructions = question.get('instructions')
        if instructions is not None and not isinstance(instructions, str):
            raise ValueError(f'question {name!r} instructions must be a str')
        criteria = question.get('criteria')
        if kind == 'choice':
            if not isinstance(criteria, dict) or not 2 <= len(criteria) <= 255:
                raise ValueError(f'question {name!r} criteria must be an object with 2..255 options')
        elif kind == 'score':
            if not isinstance(criteria, list) or not 2 <= len(criteria) <= 10:
                raise ValueError(f'question {name!r} criteria must be an array with 2..10 levels')
        elif instructions is None and criteria is None:
            raise ValueError(f'question {name!r} requires instructions or criteria')
    return parsed


class InferenceService(rpyc.Service):
    def exposed_ping(self) -> str:
        return 'pong'

    def exposed_list_methods(self) -> list[str]:
        manifest = load_manifest()
        return [model.method for model in manifest.models if model.enabled]

    def exposed_text_to_speech(
        self,
        text,
        reference_audio: bytes | None = None,
        reference_transcript: str | None = None,
        instruct: str | None = None,
        language: str | None = None,
        duration: float | None = None,
        speed: float | None = None,
        normalize_text: bool = False,
        num_step: int | None = None,
        guidance_scale: float | None = None,
        t_shift: float | None = None,
        layer_penalty_factor: float | None = None,
        position_temperature: float | None = None,
        class_temperature: float | None = None,
        denoise: bool | None = None,
        audio_chunk_duration: float | None = None,
        audio_chunk_threshold: float | None = None,
        pad_duration: float | None = None,
        fade_duration: float | None = None,
        seed: int | None = None,
        voice_clone_prompt: bytes | None = None,
        preprocess_prompt: bool | None = None,
        postprocess_output: bool | None = None,
    ):
        batch = isinstance(text, list)
        if batch:
            if not 1 <= len(text) <= MAX_BATCH_TEXTS:
                raise ValueError(f'text list must contain 1..{MAX_BATCH_TEXTS} items')
            texts = [validate_text(item) for item in text]
        else:
            texts = [validate_text(text)]
        reference_transcript = validate_optional_text(reference_transcript)
        instruct = validate_optional_text(instruct)
        language = validate_optional_text(language)
        if duration is not None:
            validate_range(duration, 0.5, 600.0, 'duration')
        if speed is not None:
            validate_range(speed, 0.5, 2.0, 'speed')
        if num_step is not None:
            validate_range(num_step, 1, 200, 'num_step')
        if guidance_scale is not None:
            validate_range(guidance_scale, 0.0, 20.0, 'guidance_scale')
        if t_shift is not None:
            validate_range(t_shift, 0.0, 10.0, 't_shift')
        if layer_penalty_factor is not None:
            validate_range(layer_penalty_factor, 0.0, 50.0, 'layer_penalty_factor')
        if position_temperature is not None:
            validate_range(position_temperature, 0.01, 50.0, 'position_temperature')
        if class_temperature is not None:
            validate_range(class_temperature, 0.0, 50.0, 'class_temperature')
        if audio_chunk_duration is not None:
            validate_range(audio_chunk_duration, 1.0, 120.0, 'audio_chunk_duration')
        if audio_chunk_threshold is not None:
            validate_range(audio_chunk_threshold, 1.0, 300.0, 'audio_chunk_threshold')
        if pad_duration is not None:
            validate_range(pad_duration, 0.0, 10.0, 'pad_duration')
        if fade_duration is not None:
            validate_range(fade_duration, 0.0, 10.0, 'fade_duration')
        if voice_clone_prompt is not None and reference_audio is not None:
            raise ValueError('voice_clone_prompt and reference_audio are mutually exclusive')
        if voice_clone_prompt is not None:
            voice_clone_prompt = validate_payload(voice_clone_prompt)
        model = find_model_by_method('text_to_speech')

        def prepare(in_dir: Path, output_path: Path) -> list[str]:
            arguments = ['--output', str(output_path)]
            for item in texts:
                arguments.extend(['--text', item])
            if reference_audio is not None:
                reference_path = in_dir / 'reference.wav'
                reference_path.write_bytes(validate_payload(reference_audio))
                arguments.extend(['--reference-audio', str(reference_path)])
            if reference_transcript is not None:
                arguments.extend(['--reference-transcript', reference_transcript])
            if instruct is not None:
                arguments.extend(['--instruct', instruct])
            if language is not None:
                arguments.extend(['--language', language])
            if duration is not None:
                arguments.extend(['--duration', str(duration)])
            if speed is not None:
                arguments.extend(['--speed', str(speed)])
            if normalize_text:
                arguments.append('--normalize-text')
            if num_step is not None:
                arguments.extend(['--num-step', str(num_step)])
            if guidance_scale is not None:
                arguments.extend(['--guidance-scale', str(guidance_scale)])
            if t_shift is not None:
                arguments.extend(['--t-shift', str(t_shift)])
            if layer_penalty_factor is not None:
                arguments.extend(['--layer-penalty-factor', str(layer_penalty_factor)])
            if position_temperature is not None:
                arguments.extend(['--position-temperature', str(position_temperature)])
            if class_temperature is not None:
                arguments.extend(['--class-temperature', str(class_temperature)])
            if denoise is not None:
                arguments.extend(['--denoise', str(denoise)])
            if audio_chunk_duration is not None:
                arguments.extend(['--audio-chunk-duration', str(audio_chunk_duration)])
            if audio_chunk_threshold is not None:
                arguments.extend(['--audio-chunk-threshold', str(audio_chunk_threshold)])
            if pad_duration is not None:
                arguments.extend(['--pad-duration', str(pad_duration)])
            if fade_duration is not None:
                arguments.extend(['--fade-duration', str(fade_duration)])
            if seed is not None:
                arguments.extend(['--seed', str(seed)])
            if voice_clone_prompt is not None:
                prompt_path = in_dir / 'prompt.pt'
                prompt_path.write_bytes(voice_clone_prompt)
                arguments.extend(['--voice-prompt', str(prompt_path)])
            if preprocess_prompt is not None:
                arguments.extend(['--preprocess-prompt', str(preprocess_prompt).lower()])
            if postprocess_output is not None:
                arguments.extend(['--postprocess-output', str(postprocess_output).lower()])
            return arguments

        return self._run_job(model, prepare, 'result.wav', multi=batch)

    def exposed_generate_music(
        self,
        text: str,
        seconds: float = 30.0,
        seed: int | None = None,
        dit: str = 'medium',
        dit_precision: str = 'fp32',
        decoder: str = 'same-l',
        decoder_precision: str = 'w8a8',
        encoder_precision: str = 'w8a8',
        cfg: float | None = None,
        negative_prompt: str | None = None,
        init_audio: bytes | None = None,
        init_noise_level: float | None = None,
        inpaint_range: str | None = None,
        max_rung: int | None = None,
        steps: int | None = None,
        apg: float | None = None,
        loras: list | None = None,
        lora_strength: float | None = None,
        lora_strengths: list | None = None,
        threads: int | None = None,
        free_models: bool | None = None,
    ) -> bytes:
        text = validate_text(text)
        negative_prompt = validate_optional_text(negative_prompt)
        validate_choice(dit, DITS, 'dit')
        validate_choice(dit_precision, PRECISIONS, 'dit_precision')
        validate_choice(decoder, DECODERS, 'decoder')
        validate_choice(decoder_precision, PRECISIONS, 'decoder_precision')
        validate_choice(encoder_precision, PRECISIONS, 'encoder_precision')
        validate_range(seconds, 1, MAX_SECONDS[dit], 'seconds')
        if cfg is not None:
            validate_range(cfg, 0.0, 20.0, 'cfg')
        if init_noise_level is not None:
            validate_range(init_noise_level, 0.01, 1.0, 'init_noise_level')
        if inpaint_range is not None:
            if init_audio is None:
                raise ValueError('inpaint_range requires init_audio')
            parts = str(inpaint_range).split(',')
            if len(parts) != 2:
                raise ValueError('inpaint_range must be "start,end"')
            start = float(parts[0])
            end = float(parts[1])
            if not 0 <= start < end <= seconds:
                raise ValueError('inpaint_range must satisfy 0 <= start < end <= seconds')
        if max_rung is not None and max_rung <= 0:
            raise ValueError('max_rung must be positive')
        if steps is not None:
            validate_range(steps, 1, 50, 'steps')
        if apg is not None:
            validate_range(apg, 0.0, 1.0, 'apg')
        if loras is not None:
            if not 1 <= len(loras) <= MAX_LORAS:
                raise ValueError(f'loras must contain 1..{MAX_LORAS} items')
            for lora in loras:
                validate_payload(lora)
            if dit_precision != 'fp32':
                raise ValueError('loras require dit_precision fp32')
            if lora_strengths is not None:
                if len(lora_strengths) != len(loras):
                    raise ValueError('lora_strengths must match loras length')
                for strength in lora_strengths:
                    validate_range(strength, 0.0, 10.0, 'lora_strengths')
        if lora_strength is not None:
            validate_range(lora_strength, 0.0, 10.0, 'lora_strength')
        if threads is not None:
            validate_range(threads, 1, 64, 'threads')
        model = find_model_by_method('generate_music')

        def prepare(in_dir: Path, output_path: Path) -> list[str]:
            arguments = [
                '--text', text,
                '--seconds', str(seconds),
                '--dit', dit,
                '--dit-precision', dit_precision,
                '--decoder', decoder,
                '--decoder-precision', decoder_precision,
                '--encoder-precision', encoder_precision,
                '--output', str(output_path),
            ]
            if seed is not None:
                arguments.extend(['--seed', str(seed)])
            if cfg is not None:
                arguments.extend(['--cfg', str(cfg)])
            if negative_prompt is not None:
                arguments.extend(['--negative-prompt', negative_prompt])
            if init_audio is not None:
                init_path = in_dir / 'init.wav'
                init_path.write_bytes(validate_payload(init_audio))
                arguments.extend(['--init-audio', str(init_path)])
            if init_noise_level is not None:
                arguments.extend(['--init-noise-level', str(init_noise_level)])
            if inpaint_range is not None:
                arguments.extend(['--inpaint-range', str(inpaint_range)])
            if max_rung is not None:
                arguments.extend(['--max-rung', str(max_rung)])
            if steps is not None:
                arguments.extend(['--steps', str(steps)])
            if apg is not None:
                arguments.extend(['--apg', str(apg)])
            if loras is not None:
                for index, lora in enumerate(loras):
                    lora_path = in_dir / f'lora-{index}.safetensors'
                    lora_path.write_bytes(lora)
                    arguments.extend(['--lora', str(lora_path)])
                    if lora_strengths is not None:
                        arguments.extend(['--lora-strength', str(lora_strengths[index])])
                if lora_strength is not None:
                    arguments.extend(['--lora-strength-default', str(lora_strength)])
            if threads is not None:
                arguments.extend(['--threads', str(threads)])
            if free_models is not None:
                arguments.extend(['--free-models', str(free_models).lower()])
            return arguments

        return self._run_job(model, prepare, 'result.wav')

    def exposed_remove_background(
        self,
        image: bytes,
        only_mask: bool = False,
        alpha_matting: bool = False,
        alpha_matting_foreground_threshold: int = 240,
        alpha_matting_background_threshold: int = 10,
        alpha_matting_erode_size: int = 10,
        post_process_mask: bool = False,
        bgcolor: list[int] | None = None,
        model: str = 'bria-rmbg',
        decontaminate: bool = False,
        vitmatte: bool = False,
        vitmatte_model: str | None = None,
        putalpha: bool = False,
        sam_prompt: str | None = None,
        threads: int | None = None,
    ) -> bytes:
        image = validate_payload(image)
        validate_choice(model, REMBG_MODELS, 'model')
        vitmatte_model = validate_optional_text(vitmatte_model)
        sam_prompt = validate_optional_text(sam_prompt)
        if sam_prompt is not None:
            if model != 'sam':
                raise ValueError('sam_prompt requires model=sam')
            try:
                parsed_prompt = json.loads(sam_prompt)
            except ValueError:
                raise ValueError('sam_prompt must be valid JSON') from None
            if not isinstance(parsed_prompt, list):
                raise ValueError('sam_prompt must be a JSON array')
        if threads is not None:
            validate_range(threads, 1, 64, 'threads')
        validate_range(alpha_matting_foreground_threshold, 0, 255, 'alpha_matting_foreground_threshold')
        validate_range(alpha_matting_background_threshold, 0, 255, 'alpha_matting_background_threshold')
        validate_range(alpha_matting_erode_size, 0, 255, 'alpha_matting_erode_size')
        if bgcolor is not None:
            values = [int(v) for v in bgcolor]
            if len(values) not in (3, 4) or any(not 0 <= v <= 255 for v in values):
                raise ValueError('bgcolor must be 3 or 4 ints in 0..255')
        spec = find_model_by_method('remove_background')

        def prepare(in_dir: Path, output_path: Path) -> list[str]:
            input_path = in_dir / 'input.png'
            input_path.write_bytes(image)
            arguments = ['--input', str(input_path), '--output', str(output_path)]
            if only_mask:
                arguments.append('--only-mask')
            if alpha_matting:
                arguments.append('--alpha-matting')
                arguments.extend(['--alpha-matting-foreground-threshold', str(alpha_matting_foreground_threshold)])
                arguments.extend(['--alpha-matting-background-threshold', str(alpha_matting_background_threshold)])
                arguments.extend(['--alpha-matting-erode-size', str(alpha_matting_erode_size)])
            if post_process_mask:
                arguments.append('--post-process-mask')
            if bgcolor is not None:
                arguments.extend(['--bgcolor', ','.join(str(int(v)) for v in bgcolor)])
            arguments.extend(['--model', model])
            if decontaminate:
                arguments.append('--decontaminate')
            if vitmatte:
                arguments.append('--vitmatte')
                if vitmatte_model is not None:
                    arguments.extend(['--vitmatte-model', vitmatte_model])
            if putalpha:
                arguments.append('--putalpha')
            if sam_prompt is not None:
                arguments.extend(['--sam-prompt', sam_prompt])
            if threads is not None:
                arguments.extend(['--threads', str(threads)])
            return arguments

        return self._run_job(spec, prepare, 'result.png')

    def exposed_interpolate_video(
        self,
        video: bytes,
        multiplier: int = 2,
        model: str = 'rife-v4.6',
        uhd: bool = False,
        tta_spatial: bool = False,
        tta_temporal: bool = False,
        jobs: str | None = None,
        gpu_id: int | None = None,
    ) -> bytes:
        video = validate_payload(video)
        validate_range(multiplier, 2, 8, 'multiplier')
        jobs = validate_optional_text(jobs)
        if jobs is not None:
            parts = jobs.split(':')
            if len(parts) != 3 or not all(part.isdigit() and int(part) > 0 for part in parts):
                raise ValueError('jobs must be "load:proc:save" positive integers')
        if gpu_id is not None and gpu_id < -1:
            raise ValueError('gpu_id must be >= -1')
        if '/' in model or '..' in model or not model.strip():
            raise ValueError('model must be a plain directory name')
        if multiplier != 2 and not model.startswith('rife-v4'):
            raise ValueError('multiplier other than 2 requires rife-v4 family model')
        spec = find_model_by_method('interpolate_video')

        def prepare(in_dir: Path, output_path: Path) -> list[str]:
            input_path = in_dir / 'input.mp4'
            input_path.write_bytes(video)
            arguments = [
                '--input', str(input_path),
                '--output', str(output_path),
                '--multiplier', str(multiplier),
                '--model', model,
            ]
            if uhd:
                arguments.append('--uhd')
            if tta_spatial:
                arguments.append('--tta-spatial')
            if tta_temporal:
                arguments.append('--tta-temporal')
            if jobs is not None:
                arguments.extend(['--jobs', jobs])
            if gpu_id is not None:
                arguments.extend(['--gpu-id', str(gpu_id)])
            return arguments

        return self._run_job(spec, prepare, 'result.mp4')

    def exposed_transcribe_audio(
        self,
        audio: bytes,
        language: str | None = None,
        task: str = 'transcribe',
        batch_size: int = 4,
        initial_prompt: str | None = None,
        hotwords: str | None = None,
        model_size: str = 'large-v3',
        diarize: bool = False,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        num_speakers: int | None = None,
        fill_nearest: bool = False,
        compute_type: str = 'int8',
        threads: int | None = None,
        beam_size: int | None = None,
        best_of: int | None = None,
        patience: float | None = None,
        length_penalty: float | None = None,
        repetition_penalty: float | None = None,
        no_repeat_ngram_size: int | None = None,
        log_prob_threshold: float | None = None,
        no_speech_threshold: float | None = None,
        compression_ratio_threshold: float | None = None,
        condition_on_previous_text: bool | None = None,
        prompt_reset_on_temperature: float | None = None,
        temperatures: list | None = None,
        prefix: str | None = None,
        suppress_blank: bool | None = None,
        suppress_tokens: list | None = None,
        prepend_punctuations: str | None = None,
        append_punctuations: str | None = None,
        max_new_tokens: int | None = None,
        clip_timestamps: str | None = None,
        hallucination_silence_threshold: float | None = None,
        suppress_numerals: bool | None = None,
    ) -> bytes:
        audio = validate_payload(audio)
        language = validate_optional_text(language)
        initial_prompt = validate_optional_text(initial_prompt)
        hotwords = validate_optional_text(hotwords)
        validate_choice(task, TASKS, 'task')
        validate_range(batch_size, 1, 16, 'batch_size')
        validate_choice(model_size, WHISPERX_SIZES, 'model_size')
        if min_speakers is not None:
            validate_range(min_speakers, 1, 50, 'min_speakers')
        if max_speakers is not None:
            validate_range(max_speakers, 1, 50, 'max_speakers')
        if min_speakers is not None and max_speakers is not None and min_speakers > max_speakers:
            raise ValueError('min_speakers must not exceed max_speakers')
        if num_speakers is not None:
            validate_range(num_speakers, 1, 50, 'num_speakers')
            if min_speakers is not None or max_speakers is not None:
                raise ValueError('num_speakers is mutually exclusive with min_speakers/max_speakers')
        validate_choice(compute_type, COMPUTE_TYPES, 'compute_type')
        if threads is not None:
            validate_range(threads, 1, 64, 'threads')
        if beam_size is not None:
            validate_range(beam_size, 0, 20, 'beam_size')
        if best_of is not None:
            validate_range(best_of, 0, 20, 'best_of')
        if patience is not None:
            validate_range(patience, 0.0, 10.0, 'patience')
        if length_penalty is not None:
            validate_range(length_penalty, -10.0, 10.0, 'length_penalty')
        if repetition_penalty is not None:
            validate_range(repetition_penalty, 0.0, 10.0, 'repetition_penalty')
        if no_repeat_ngram_size is not None:
            validate_range(no_repeat_ngram_size, 0, 100, 'no_repeat_ngram_size')
        if log_prob_threshold is not None:
            validate_range(log_prob_threshold, -20.0, 0.0, 'log_prob_threshold')
        if no_speech_threshold is not None:
            validate_range(no_speech_threshold, 0.0, 1.0, 'no_speech_threshold')
        if compression_ratio_threshold is not None:
            validate_range(compression_ratio_threshold, 0.0, 10.0, 'compression_ratio_threshold')
        if prompt_reset_on_temperature is not None:
            validate_range(prompt_reset_on_temperature, 0.0, 2.0, 'prompt_reset_on_temperature')
        if temperatures is not None:
            if not 1 <= len(temperatures) <= 20:
                raise ValueError('temperatures must contain 1..20 items')
            for temperature in temperatures:
                validate_range(temperature, 0.0, 2.0, 'temperatures')
        prefix = validate_optional_text(prefix)
        if suppress_tokens is not None:
            if not 1 <= len(suppress_tokens) <= 100:
                raise ValueError('suppress_tokens must contain 1..100 items')
            for token in suppress_tokens:
                validate_range(token, -100000, 100000, 'suppress_tokens')
        prepend_punctuations = validate_optional_text(prepend_punctuations)
        append_punctuations = validate_optional_text(append_punctuations)
        if max_new_tokens is not None:
            validate_range(max_new_tokens, 1, 10000, 'max_new_tokens')
        if clip_timestamps is not None:
            clip_timestamps = validate_optional_text(clip_timestamps)
            for part in str(clip_timestamps).split(','):
                if not part:
                    raise ValueError('clip_timestamps must be comma-separated floats')
                float(part)
        if hallucination_silence_threshold is not None:
            validate_range(hallucination_silence_threshold, 0.1, 300.0, 'hallucination_silence_threshold')
        model = find_model_by_method('transcribe_audio')

        def prepare(in_dir: Path, output_path: Path) -> list[str]:
            input_path = in_dir / 'input.wav'
            input_path.write_bytes(audio)
            arguments = [
                '--input', str(input_path),
                '--output', str(output_path),
                '--task', task,
                '--batch-size', str(batch_size),
                '--model-size', model_size,
                '--compute-type', compute_type,
            ]
            if language is not None:
                arguments.extend(['--language', language])
            if initial_prompt is not None:
                arguments.extend(['--initial-prompt', initial_prompt])
            if hotwords is not None:
                arguments.extend(['--hotwords', hotwords])
            if diarize:
                arguments.append('--diarize')
            if min_speakers is not None:
                arguments.extend(['--min-speakers', str(min_speakers)])
            if max_speakers is not None:
                arguments.extend(['--max-speakers', str(max_speakers)])
            if num_speakers is not None:
                arguments.extend(['--num-speakers', str(num_speakers)])
            if fill_nearest:
                arguments.append('--fill-nearest')
            if threads is not None:
                arguments.extend(['--threads', str(threads)])
            if beam_size is not None:
                arguments.extend(['--beam-size', str(beam_size)])
            if best_of is not None:
                arguments.extend(['--best-of', str(best_of)])
            if patience is not None:
                arguments.extend(['--patience', str(patience)])
            if length_penalty is not None:
                arguments.extend(['--length-penalty', str(length_penalty)])
            if repetition_penalty is not None:
                arguments.extend(['--repetition-penalty', str(repetition_penalty)])
            if no_repeat_ngram_size is not None:
                arguments.extend(['--no-repeat-ngram-size', str(no_repeat_ngram_size)])
            if log_prob_threshold is not None:
                arguments.extend(['--log-prob-threshold', str(log_prob_threshold)])
            if no_speech_threshold is not None:
                arguments.extend(['--no-speech-threshold', str(no_speech_threshold)])
            if compression_ratio_threshold is not None:
                arguments.extend(['--compression-ratio-threshold', str(compression_ratio_threshold)])
            if condition_on_previous_text is not None:
                arguments.extend(['--condition-on-previous-text', str(condition_on_previous_text).lower()])
            if prompt_reset_on_temperature is not None:
                arguments.extend(['--prompt-reset-on-temperature', str(prompt_reset_on_temperature)])
            if temperatures is not None:
                arguments.extend(['--temperatures', ','.join(str(v) for v in temperatures)])
            if prefix is not None:
                arguments.extend(['--prefix', prefix])
            if suppress_blank is not None:
                arguments.extend(['--suppress-blank', str(suppress_blank).lower()])
            if suppress_tokens is not None:
                arguments.extend(['--suppress-tokens', ','.join(str(v) for v in suppress_tokens)])
            if prepend_punctuations is not None:
                arguments.extend(['--prepend-punctuations', prepend_punctuations])
            if append_punctuations is not None:
                arguments.extend(['--append-punctuations', append_punctuations])
            if max_new_tokens is not None:
                arguments.extend(['--max-new-tokens', str(max_new_tokens)])
            if clip_timestamps is not None:
                arguments.extend(['--clip-timestamps', clip_timestamps])
            if hallucination_silence_threshold is not None:
                arguments.extend(['--hallucination-silence-threshold', str(hallucination_silence_threshold)])
            if suppress_numerals is not None:
                arguments.extend(['--suppress-numerals', str(suppress_numerals).lower()])
            return arguments

        return self._run_job(model, prepare, 'result.json')

    def exposed_estimate_depth(self, image: bytes, model: str = 'small') -> bytes:
        image = validate_payload(image)
        validate_choice(model, DEPTH_MODELS, 'model')
        spec = find_model_by_method('estimate_depth')
        out_name = 'result.npy' if model.startswith('metric') else 'result.png'

        def prepare(in_dir: Path, output_path: Path) -> list[str]:
            input_path = in_dir / 'input.png'
            input_path.write_bytes(image)
            return [
                '--input', str(input_path),
                '--output', str(output_path),
                '--model', model,
            ]

        return self._run_job(spec, prepare, out_name)

    def exposed_detect_scenes(self, video: bytes, threshold: float = 0.5) -> bytes:
        video = validate_payload(video)
        if not 0.0 < threshold < 1.0:
            raise ValueError('threshold must be between 0 and 1 exclusive')
        model = find_model_by_method('detect_scenes')

        def prepare(in_dir: Path, output_path: Path) -> list[str]:
            input_path = in_dir / 'input.mp4'
            input_path.write_bytes(video)
            return ['--input', str(input_path), '--output', str(output_path), '--threshold', str(threshold)]

        return self._run_job(model, prepare, 'result.json')

    def exposed_compare_texts(
        self,
        text1: str,
        text2: str,
        batch_size: int = 32,
        device: str = 'cpu',
        prompt: str | None = None,
        prompt_name: str | None = None,
        truncate_dim: int | None = None,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> bytes:
        if not isinstance(text1, str):
            raise ValueError('text1 must be a str')
        if not isinstance(text2, str):
            raise ValueError('text2 must be a str')
        text1 = validate_text(text1)
        text2 = validate_text(text2)
        if not text1.strip():
            raise ValueError('text1 must not be empty')
        if not text2.strip():
            raise ValueError('text2 must not be empty')
        validate_int(batch_size, 1, 128, 'batch_size')
        validate_choice(device, DEVICES, 'device')
        prompt = validate_optional_str(prompt, 'prompt')
        prompt_name = validate_optional_str(prompt_name, 'prompt_name')
        if truncate_dim is not None:
            validate_int(truncate_dim, 1, RUBERT_STS_EMBEDDING_DIM, 'truncate_dim')
        validate_bool(normalize_embeddings, 'normalize_embeddings')
        validate_bool(show_progress_bar, 'show_progress_bar')
        model = find_model_by_method('compare_texts')

        def prepare(in_dir: Path, output_path: Path) -> list[str]:
            input_path = in_dir / 'input.json'
            input_path.write_text(
                json.dumps({'text1': text1, 'text2': text2}, ensure_ascii=False),
                encoding='utf-8',
            )
            arguments = [
                '--input', str(input_path),
                '--output', str(output_path),
                '--batch-size', str(batch_size),
                '--device', device,
                '--normalize-embeddings', str(normalize_embeddings).lower(),
                '--show-progress-bar', str(show_progress_bar).lower(),
            ]
            if prompt is not None:
                arguments.extend(['--prompt', prompt])
            if prompt_name is not None:
                arguments.extend(['--prompt-name', prompt_name])
            if truncate_dim is not None:
                arguments.extend(['--truncate-dim', str(truncate_dim)])
            return arguments

        return self._run_job(model, prepare, 'result.json')

    def exposed_summarize_text(
        self,
        text: str,
        max_length: int | None = None,
        min_length: int | None = None,
        num_beams: int = 5,
        repetition_penalty: float = 1.0,
        do_sample: bool = False,
        top_p: float = 0.9,
        temperature: float = 1.0,
        top_k: int = 50,
        early_stopping: bool = False,
        length_penalty: float = 1.0,
        encoder_no_repeat_ngram_size: int = 0,
        bad_words_ids: str | None = None,
        forced_bos_token_id: int | None = None,
        forced_eos_token_id: int | None = None,
        remove_invalid_values: bool = False,
        min_new_tokens: int | None = 17,
        max_new_tokens: int | None = 200,
        no_repeat_ngram_size: int = 4,
    ) -> bytes:
        if not isinstance(text, str):
            raise ValueError('text must be a str')
        text = validate_text(text)
        if not text.strip():
            raise ValueError('text must not be empty')
        if max_length is not None:
            validate_int(max_length, 1, 2000, 'max_length')
        if min_length is not None:
            validate_int(min_length, 0, 2000, 'min_length')
        validate_int(num_beams, 1, 20, 'num_beams')
        validate_float(repetition_penalty, 0.5, 50.0, 'repetition_penalty')
        validate_bool(do_sample, 'do_sample')
        validate_float(top_p, 0.0, 1.0, 'top_p')
        validate_float(temperature, 0.01, 100.0, 'temperature')
        validate_int(top_k, 0, 1000, 'top_k')
        validate_bool(early_stopping, 'early_stopping')
        validate_float(length_penalty, -10.0, 10.0, 'length_penalty')
        validate_int(encoder_no_repeat_ngram_size, 0, 100, 'encoder_no_repeat_ngram_size')
        bad_words_ids = validate_bad_words_ids(bad_words_ids, FREDT5_VOCAB_SIZE - 1)
        if forced_bos_token_id is not None:
            validate_int(forced_bos_token_id, 0, FREDT5_VOCAB_SIZE - 1, 'forced_bos_token_id')
        if forced_eos_token_id is not None:
            validate_int(forced_eos_token_id, 0, FREDT5_VOCAB_SIZE - 1, 'forced_eos_token_id')
        validate_bool(remove_invalid_values, 'remove_invalid_values')
        if min_new_tokens is not None:
            validate_int(min_new_tokens, 0, 2000, 'min_new_tokens')
        if max_new_tokens is not None:
            validate_int(max_new_tokens, 1, 2000, 'max_new_tokens')
        validate_int(no_repeat_ngram_size, 0, 100, 'no_repeat_ngram_size')
        model = find_model_by_method('summarize_text')

        def prepare(in_dir: Path, output_path: Path) -> list[str]:
            input_path = in_dir / 'input.txt'
            input_path.write_text(text, encoding='utf-8')
            arguments = [
                '--input', str(input_path),
                '--output', str(output_path),
                '--num-beams', str(num_beams),
                '--repetition-penalty', str(repetition_penalty),
                '--top-p', str(top_p),
                '--temperature', str(temperature),
                '--top-k', str(top_k),
                '--length-penalty', str(length_penalty),
                '--encoder-no-repeat-ngram-size', str(encoder_no_repeat_ngram_size),
                '--no-repeat-ngram-size', str(no_repeat_ngram_size),
                '--early-stopping', str(early_stopping).lower(),
                '--remove-invalid-values', str(remove_invalid_values).lower(),
            ]
            if max_length is not None:
                arguments.extend(['--max-length', str(max_length)])
            if min_length is not None:
                arguments.extend(['--min-length', str(min_length)])
            if min_new_tokens is not None:
                arguments.extend(['--min-new-tokens', str(min_new_tokens)])
            if max_new_tokens is not None:
                arguments.extend(['--max-new-tokens', str(max_new_tokens)])
            if do_sample:
                arguments.append('--do-sample')
            if bad_words_ids is not None:
                arguments.extend(['--bad-words-ids', bad_words_ids])
            if forced_bos_token_id is not None:
                arguments.extend(['--forced-bos-token-id', str(forced_bos_token_id)])
            if forced_eos_token_id is not None:
                arguments.extend(['--forced-eos-token-id', str(forced_eos_token_id)])
            return arguments

        return self._run_job(model, prepare, 'result.json')

    def exposed_summarize_code(
        self,
        text: str,
        max_length: int = 256,
        min_length: int = 1,
        num_beams: int = 5,
        early_stopping: bool | None = None,
        length_penalty: float = 2.0,
        no_repeat_ngram_size: int = 3,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.0,
        encoder_no_repeat_ngram_size: int = 0,
        max_new_tokens: int | None = None,
        min_new_tokens: int | None = None,
        bad_words_ids: str | None = None,
        forced_bos_token_id: int | None = None,
        forced_eos_token_id: int | None = None,
        remove_invalid_values: bool | None = None,
    ) -> bytes:
        if not isinstance(text, str):
            raise ValueError('text must be a str')
        text = validate_text(text)
        if not text.strip():
            raise ValueError('text must not be empty')
        validate_int(max_length, 1, 2000, 'max_length')
        validate_int(min_length, 0, 2000, 'min_length')
        validate_int(num_beams, 1, 20, 'num_beams')
        if early_stopping is not None:
            validate_bool(early_stopping, 'early_stopping')
        validate_float(length_penalty, -10.0, 10.0, 'length_penalty')
        validate_int(no_repeat_ngram_size, 0, 100, 'no_repeat_ngram_size')
        validate_bool(do_sample, 'do_sample')
        validate_float(temperature, 0.01, 100.0, 'temperature')
        validate_float(top_p, 0.0, 1.0, 'top_p')
        validate_int(top_k, 0, 1000, 'top_k')
        validate_float(repetition_penalty, 0.5, 50.0, 'repetition_penalty')
        validate_int(encoder_no_repeat_ngram_size, 0, 100, 'encoder_no_repeat_ngram_size')
        if max_new_tokens is not None:
            validate_int(max_new_tokens, 1, 2000, 'max_new_tokens')
        if min_new_tokens is not None:
            validate_int(min_new_tokens, 0, 2000, 'min_new_tokens')
        bad_words_ids = validate_bad_words_ids(bad_words_ids, CODET5_VOCAB_SIZE - 1)
        if forced_bos_token_id is not None:
            validate_int(forced_bos_token_id, 0, CODET5_VOCAB_SIZE - 1, 'forced_bos_token_id')
        if forced_eos_token_id is not None:
            validate_int(forced_eos_token_id, 0, CODET5_VOCAB_SIZE - 1, 'forced_eos_token_id')
        if remove_invalid_values is not None:
            validate_bool(remove_invalid_values, 'remove_invalid_values')
        model = find_model_by_method('summarize_code')

        def prepare(in_dir: Path, output_path: Path) -> list[str]:
            input_path = in_dir / 'input.txt'
            input_path.write_text(text, encoding='utf-8')
            arguments = [
                '--input', str(input_path),
                '--output', str(output_path),
                '--max-length', str(max_length),
                '--min-length', str(min_length),
                '--num-beams', str(num_beams),
                '--length-penalty', str(length_penalty),
                '--no-repeat-ngram-size', str(no_repeat_ngram_size),
                '--temperature', str(temperature),
                '--top-p', str(top_p),
                '--top-k', str(top_k),
                '--repetition-penalty', str(repetition_penalty),
                '--encoder-no-repeat-ngram-size', str(encoder_no_repeat_ngram_size),
            ]
            if early_stopping is not None:
                arguments.extend(['--early-stopping', str(early_stopping).lower()])
            if do_sample:
                arguments.append('--do-sample')
            if max_new_tokens is not None:
                arguments.extend(['--max-new-tokens', str(max_new_tokens)])
            if min_new_tokens is not None:
                arguments.extend(['--min-new-tokens', str(min_new_tokens)])
            if bad_words_ids is not None:
                arguments.extend(['--bad-words-ids', bad_words_ids])
            if forced_bos_token_id is not None:
                arguments.extend(['--forced-bos-token-id', str(forced_bos_token_id)])
            if forced_eos_token_id is not None:
                arguments.extend(['--forced-eos-token-id', str(forced_eos_token_id)])
            if remove_invalid_values is not None:
                arguments.extend(['--remove-invalid-values', str(remove_invalid_values).lower()])
            return arguments

        return self._run_job(model, prepare, 'result.json')

    def exposed_decide(
        self,
        situation: str,
        questions: str,
        device: str = 'cpu',
        temperature: float | None = None,
    ) -> bytes:
        if not isinstance(situation, str):
            raise ValueError('situation must be a str')
        situation = validate_text(situation)
        if not situation.strip():
            raise ValueError('situation must not be empty')
        if not isinstance(questions, str):
            raise ValueError('questions must be a str')
        questions = validate_text(questions)
        validate_choice(device, DEVICES, 'device')
        if temperature is not None:
            validate_float(temperature, 0.01, 10.0, 'temperature')
        parsed = validate_questions(questions)
        model = find_model_by_method('decide')

        def prepare(in_dir: Path, output_path: Path) -> list[str]:
            input_path = in_dir / 'input.json'
            input_path.write_text(
                json.dumps({'situation': situation, 'questions': parsed}, ensure_ascii=False),
                encoding='utf-8',
            )
            arguments = ['--input', str(input_path), '--output', str(output_path), '--device', device]
            if temperature is not None:
                arguments.extend(['--temperature', str(temperature)])
            return arguments

        return self._run_job(model, prepare, 'result.json')

    def exposed_segment_text(
        self,
        text: str,
        device: str = 'cpu',
        threshold: float | None = None,
    ) -> bytes:
        if not isinstance(text, str):
            raise ValueError('text must be a str')
        text = validate_text(text)
        if not text.strip():
            raise ValueError('text must not be empty')
        validate_choice(device, DEVICES, 'device')
        if threshold is not None:
            validate_float(threshold, 0.0, 1.0, 'threshold')
        model = find_model_by_method('segment_text')

        def prepare(in_dir: Path, output_path: Path) -> list[str]:
            input_path = in_dir / 'input.txt'
            input_path.write_text(text, encoding='utf-8')
            arguments = ['--input', str(input_path), '--output', str(output_path), '--device', device]
            if threshold is not None:
                arguments.extend(['--threshold', str(threshold)])
            return arguments

        return self._run_job(model, prepare, 'result.json')

    def exposed_create_voice_clone_prompt(
        self,
        reference_audio: bytes,
        reference_transcript: str | None = None,
        preprocess_prompt: bool = True,
    ) -> bytes:
        reference_audio = validate_payload(reference_audio)
        reference_transcript = validate_optional_text(reference_transcript)
        model = find_model_by_method('create_voice_clone_prompt')

        def prepare(in_dir: Path, output_path: Path) -> list[str]:
            reference_path = in_dir / 'reference.wav'
            reference_path.write_bytes(reference_audio)
            arguments = [
                '--reference-audio', str(reference_path),
                '--prompt-out', str(output_path),
                '--preprocess-prompt', str(preprocess_prompt).lower(),
            ]
            if reference_transcript is not None:
                arguments.extend(['--reference-transcript', reference_transcript])
            return arguments

        return self._run_job(model, prepare, 'prompt.pt')

    def _run_job(
        self,
        model: ModelSpec,
        prepare: Callable[[Path, Path], list[str]],
        out_name: str,
        multi: bool = False,
    ):
        with JOB_SLOT:
            job_id = uuid.uuid4().hex
            in_dir = DATA_IN / job_id
            out_dir = DATA_OUT / job_id
            in_dir.mkdir(parents=True)
            out_dir.mkdir(parents=True)
            try:
                output_path = out_dir / out_name
                arguments = prepare(in_dir, output_path)
                cli_path = str(resolve_path(model.cli))
                if model.python:
                    command = [str(resolve_path(model.python)), cli_path, *arguments]
                else:
                    command = [cli_path, *arguments]

                logger.info('job %s started model=%s', job_id, model.name)
                started = time.monotonic()
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                try:
                    _, stderr = process.communicate(timeout=model.timeout_seconds)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.communicate()
                    logger.error('job %s timed out after %ss', job_id, model.timeout_seconds)
                    raise RuntimeError(
                        f'model {model.name!r} timed out after {model.timeout_seconds}s'
                    )
                elapsed = time.monotonic() - started

                if process.returncode != 0:
                    logger.error('job %s failed: %s', job_id, stderr[-2000:])
                    raise RuntimeError(
                        f'model {model.name!r} failed (exit {process.returncode}): {stderr[-500:]}'
                    )

                logger.info('job %s done in %.1fs', job_id, elapsed)
                if multi:
                    parts = sorted(out_dir.glob(out_name.replace('.', '-*.')))
                    if not parts:
                        raise RuntimeError(f'model {model.name!r} produced no output files')
                    return [part.read_bytes() for part in parts]
                if not output_path.exists():
                    raise RuntimeError(f'model {model.name!r} produced no output file')
                return output_path.read_bytes()
            finally:
                shutil.rmtree(in_dir, ignore_errors=True)
                shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == '__main__':
    DATA_IN.mkdir(parents=True, exist_ok=True)
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    for stale in (*DATA_IN.iterdir(), *DATA_OUT.iterdir()):
        shutil.rmtree(stale, ignore_errors=True)
    ThreadedServer(
        InferenceService,
        port=PORT,
        protocol_config={
            'allow_all_attrs': False,
            'allow_pickle': False,
            'allow_setattr': False,
            'allow_delattr': False,
            'include_local_traceback': False,
            'include_local_version': False,
        },
    ).start()
