import os
import subprocess
import warnings
from functools import lru_cache
import mimetypes
import torch


warnings.filterwarnings("ignore")

torch.set_num_threads(6)
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"

# Configuration
MEDIA_PATH = "assets/videos/movie-review-it.webm"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"

print(f"CPU Optimization: Using {torch.get_num_threads()} threads")


def create_output_directory(media_path):
    filename = os.path.splitext(os.path.basename(media_path))[0]
    folder_name = filename.replace("-", "_")
    output_dir = os.path.join("output", folder_name)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory created: {output_dir}")
    return output_dir


@lru_cache(maxsize=1)
def get_whisper_model(model_size="medium", device=DEVICE, compute_type=COMPUTE_TYPE):
    from faster_whisper import WhisperModel, BatchedInferencePipeline

    print(f"Loading Whisper model: {model_size} on {device}...")
    model = WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        cpu_threads=4,
        num_workers=1,
    )
    batched_model = BatchedInferencePipeline(model=model)
    return batched_model


def get_transformer_models():
    from transformers import pipeline

    print("Loading transformer models...")
    models = {}

    try:
        print("  - Loading emotion model...")
        models["emotion"] = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            device=0 if DEVICE == "cuda" else -1,
        )
        models["emotion"].model.eval()
    except Exception as e:
        print(f"Warning: Could not load emotion model: {e}")
        models["emotion"] = None

    try:
        print("  - Loading sentiment model...")
        models["sentiment"] = pipeline(
            "text-classification",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            device=0 if DEVICE == "cuda" else -1,
        )
        models["sentiment"].model.eval()
    except Exception as e:
        print(f"Warning: Could not load sentiment model: {e}")
        models["sentiment"] = None

    try:
        print("  - Loading summarization model...")
        models["summarizer"] = pipeline(
            "summarization",
            model="facebook/bart-large-cnn",
            device=0 if DEVICE == "cuda" else -1,
        )
        models["summarizer"].model.eval()
    except Exception as e:
        print(f"Warning: Could not load summarizer model: {e}")
        models["summarizer"] = None

    try:
        print("  - Loading zero-shot model...")
        models["zero_shot"] = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=0 if DEVICE == "cuda" else -1,
        )
        models["zero_shot"].model.eval()
    except Exception as e:
        print(f"Warning: Could not load zero-shot model: {e}")
        models["zero_shot"] = None

    print("All models loaded successfully!")
    return models


def detect_file_type(file_path):
    mime_type, _ = mimetypes.guess_type(file_path)

    if mime_type is None:
        ext = os.path.splitext(file_path)[1].lower()
        audio_exts = [".mp3", ".wav", ".flac", ".aac", ".ogg", ".m4a", ".wma"]
        video_exts = [".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm", ".m4v"]

        if ext in audio_exts:
            return "audio"
        elif ext in video_exts:
            return "video"
        else:
            return "unknown"

    if mime_type.startswith("audio/"):
        return "audio"
    elif mime_type.startswith("video/"):
        return "video"
    else:
        return "unknown"


def extract_audio_from_video(
    video_path, output_dir, output_filename="extracted_audio.mp3"
):
    output_path = os.path.join(output_dir, output_filename)
    print(f"Extracting audio from video: {video_path}...")

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-vn",
        "-acodec",
        "libmp3lame",
        "-q:a",
        "2",
        output_path,
        "-loglevel",
        "error",
    ]

    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(f"Audio extracted to {output_path}")
    return output_path


def process_media_file(media_path, output_dir):
    if not os.path.exists(media_path):
        raise FileNotFoundError(f"Media file not found: {media_path}")

    file_type = detect_file_type(media_path)
    print(f"Detected file type: {file_type}")

    if file_type == "video":
        print("Processing video file...")
        audio_path = extract_audio_from_video(
            media_path, output_dir, output_filename="extracted_audio.mp3"
        )
    elif file_type == "audio":
        print("Processing audio file directly...")
        audio_path = media_path
    else:
        raise ValueError(
            f"Unsupported file type. Please provide an audio or video file."
        )

    return audio_path


def convert_to_wav_16k_mono(
    src_audio_path, output_dir, dst_filename="audio_16k_mono.wav"
):
    dst_audio_path = os.path.join(output_dir, dst_filename)
    print(f"Converting {src_audio_path} to 16kHz mono WAV...")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        src_audio_path,
        "-ac",
        "1",
        "-ar",
        "16000",
        "-vn",
        "-acodec",
        "pcm_s16le",
        dst_audio_path,
        "-loglevel",
        "error",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return dst_audio_path


def transcribe_and_translate_whisper(
    audio_path,
    output_dir,
    model_size="medium",
    raw_filename="transcription_raw.txt",
    translated_filename="transcription_en.txt",
):
    batched_model = get_whisper_model(model_size)

    batch_size_cpu = 4 if DEVICE == "cpu" else 16

    print(f"Performing batched transcription (batch_size={batch_size_cpu})...")

    with torch.inference_mode():
        segments, info = batched_model.transcribe(
            audio_path,
            batch_size=batch_size_cpu,
            task="transcribe",
            vad_filter=True,
            language=None,
        )

        segments_list = list(segments)
        raw_text = " ".join([seg.text.strip() for seg in segments_list])
        detected_lang = info.language

    print(f"Detected language: {detected_lang}")

    save_raw = os.path.join(output_dir, raw_filename)
    with open(save_raw, "w", encoding="utf-8") as f:
        f.write(raw_text)
    print(f"Raw transcription saved to {save_raw}")

    needs_translation = detected_lang.lower() not in ("en", "eng", "english")
    translated_text = raw_text

    if needs_translation:
        print("Translating to English...")
        with torch.inference_mode():
            trans_segments, _ = batched_model.transcribe(
                audio_path, batch_size=batch_size_cpu, task="translate", vad_filter=True
            )
            translated_text = " ".join([seg.text.strip() for seg in trans_segments])

    save_translated = os.path.join(output_dir, translated_filename)
    with open(save_translated, "w", encoding="utf-8") as f:
        f.write(translated_text)
    print(f"English transcription saved to {save_translated}")

    return {
        "detected_language": detected_lang,
        "raw_transcription": raw_text,
        "translated_transcription": translated_text,
    }


def analyze_emotion_sentiment_intent(
    text, output_dir, out_filename="detailed_analysis.txt"
):
    print("\n" + "=" * 60)
    print("ANALYZING TRANSCRIBED CONTENT")
    print("=" * 60)

    models = get_transformer_models()
    emotion_classifier = models.get("emotion")
    sentiment_analyzer = models.get("sentiment")
    summarizer = models.get("summarizer")
    zero_shot = models.get("zero_shot")

    max_chunk = 400
    text_chunks = [
        text[i : i + max_chunk]
        for i in range(0, len(text), max_chunk)
        if text[i : i + max_chunk].strip()
    ]

    with torch.inference_mode():
        # --- Emotion Analysis (FIXED) ---
        print("\nEMOTION ANALYSIS:")
        emotion_scores = {}
        dominant_emotion = None

        if emotion_classifier:
            emotion_chunks = text_chunks[:3]
            try:
                for chunk in emotion_chunks:
                    # FIXED: Pass top_k in __call__ method
                    results = emotion_classifier(chunk, top_k=None)
                    # Results is now [{'label': '...', 'score': ...}, ...]
                    for item in results:
                        lbl, sc = item["label"], float(item["score"])
                        emotion_scores[lbl] = emotion_scores.get(lbl, 0.0) + sc

                if emotion_chunks:
                    for k in emotion_scores.keys():
                        emotion_scores[k] /= len(emotion_chunks)
                dominant_emotion = (
                    max(emotion_scores, key=emotion_scores.get)
                    if emotion_scores
                    else None
                )
            except Exception as e:
                print(f"Emotion analysis error: {e}")

        # --- Sentiment Analysis (FIXED) ---
        print("\nSENTIMENT ANALYSIS:")
        sentiment_totals = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
        overall_sentiment = "neutral"
        sentiment_confidence = 0.0

        if sentiment_analyzer:
            sentiment_chunks = [chunk[:512] for chunk in text_chunks[:4]]
            try:
                count = 0
                for chunk in sentiment_chunks:
                    # FIXED: Pass top_k in __call__ method
                    results = sentiment_analyzer(chunk, top_k=None)
                    # Results is now [{'label': '...', 'score': ...}, ...]
                    for item in results:
                        label = item["label"].lower()
                        if label in sentiment_totals:
                            sentiment_totals[label] += item["score"]
                    count += 1

                if count > 0:
                    for k in sentiment_totals:
                        sentiment_totals[k] /= count
                overall_sentiment = max(sentiment_totals, key=sentiment_totals.get)
                sentiment_confidence = sentiment_totals[overall_sentiment]
            except Exception as e:
                print(f"Sentiment analysis error: {e}")

        # --- Summarization ---
        print("\nGENERATING SUMMARY:")
        summary_text = text[:300] + "..."

        if summarizer:
            try:
                seed = text[:800]
                summary_text = summarizer(
                    seed, max_length=100, min_length=20, do_sample=False
                )[0]["summary_text"]
            except Exception as e:
                print(f"Summarization error: {e}")

        # --- Intent Detection ---
        print("\nDETECTING INTENT:")
        candidate_intents = [
            "Educational/Tutorial",
            "Entertainment",
            "Informative/News",
            "Motivational",
            "Review/Opinion",
            "Story/Narrative",
            "Religious/Spiritual",
            "Political/Opinion",
            "Social Awareness",
            "Personal Experience",
            "Technology or Product Demo",
            "Comedy or Satire",
        ]

        primary_intent = None
        intent_scores = {}

        if zero_shot:
            try:
                zs = zero_shot(
                    text[:800], candidate_labels=candidate_intents, multi_label=False
                )
                primary_intent = zs["labels"][0]
                intent_scores = dict(zip(zs["labels"], zs["scores"]))
            except Exception as e:
                print(f"Intent detection error: {e}")

    # --- Output Results ---
    print("\n--- RESULTS ---")
    print(f"Dominant Emotion: {dominant_emotion}")
    print(f"Overall Sentiment: {overall_sentiment} ({sentiment_confidence:.2f})")
    print(f"Primary Intent: {primary_intent}")

    # --- Save to File ---
    out_file = os.path.join(output_dir, out_filename)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\nCOMPLETE MEDIA ANALYSIS\n" + "=" * 60 + "\n\n")
        f.write(f"Dominant Emotion: {dominant_emotion}\n")
        f.write(
            f"Overall Sentiment: {overall_sentiment} ({sentiment_confidence:.2f})\n"
        )
        f.write(f"Primary Intent: {primary_intent}\n\n")

        f.write("Emotion Scores:\n")
        for e, s in sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True):
            f.write(f"  {e}: {s*100:.2f}%\n")

        f.write("\nSentiment Breakdown:\n")
        for k, v in sentiment_totals.items():
            f.write(f"  {k.title()}: {v:.3f}\n")

        f.write("\nIntent Scores:\n")
        for intent, score in intent_scores.items():
            f.write(f"  {intent}: {score:.3f}\n")

        f.write("\nSummary:\n")
        f.write(summary_text + "\n\n")

        f.write("=" * 60 + "\nTRANSCRIPT\n" + "=" * 60 + "\n")
        f.write(text + "\n")

    print(f"\nAnalysis saved to '{out_file}'")

    return {
        "dominant_emotion": dominant_emotion,
        "emotion_scores": emotion_scores,
        "overall_sentiment": overall_sentiment,
        "sentiment_confidence": sentiment_confidence,
        "sentiment_breakdown": sentiment_totals,
        "primary_intent": primary_intent,
        "intent_scores": intent_scores,
        "summary_text": summary_text,
    }


if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    print(f"Compute type: {COMPUTE_TYPE}\n")

    print("Step 1: Creating output directory...")
    output_directory = create_output_directory(MEDIA_PATH)
    print(f"All results will be saved in: {output_directory}\n")

    print("Step 2: Processing media file...")
    audio_file = process_media_file(MEDIA_PATH, output_directory)

    print("\nStep 3: Converting audio format...")
    wav_16k = convert_to_wav_16k_mono(
        audio_file, output_directory, dst_filename="audio_16k_mono.wav"
    )

    print("\nStep 4: Transcribing with optimized faster-whisper...")
    results = transcribe_and_translate_whisper(
        wav_16k,
        output_directory,
        model_size="medium",
        raw_filename="transcription_raw.txt",
        translated_filename="transcription_en.txt",
    )

    print("\n---- TRANSCRIPTION RESULTS ----")
    print("Detected language:", results["detected_language"])
    print("\nTranscription preview:")
    print(results["translated_transcription"][:1000])

    print("\nStep 5: Analyzing content...")
    analysis_results = analyze_emotion_sentiment_intent(
        results["translated_transcription"],
        output_directory,
        out_filename="detailed_analysis.txt",
    )
