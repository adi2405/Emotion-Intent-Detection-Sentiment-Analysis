import os
import subprocess
import warnings
from functools import lru_cache
import torch

warnings.filterwarnings("ignore")

# Configuration
YT_URL = "https://youtu.be/5_X0oCdFwLo?si=A4Frgw3dgq75Lo_0"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"


# Model cache decorator
@lru_cache(maxsize=1)
def get_whisper_model(model_size="medium", device=DEVICE, compute_type=COMPUTE_TYPE):
    from faster_whisper import WhisperModel, BatchedInferencePipeline

    print(f"Loading Whisper model: {model_size} on {device}...")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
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
            top_k=None,
            device=0 if DEVICE == "cuda" else -1,
        )
    except Exception as e:
        print(f"Warning: Could not load emotion model: {e}")
        models["emotion"] = None

    try:
        print("  - Loading sentiment model...")
        models["sentiment"] = pipeline(
            "text-classification",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            return_all_scores=True,
            device=0 if DEVICE == "cuda" else -1,
        )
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
    except Exception as e:
        print(f"Warning: Could not load zero-shot model: {e}")
        models["zero_shot"] = None

    print("All models loaded successfully!")
    return models


def download_youtube_audio(url, output="yt_audio.mp3"):
    import yt_dlp

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output.replace(".mp3", ""),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
        "no_warnings": True,
    }
    print(f"Downloading audio from {url}...")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    if not os.path.exists(output):
        candidates = [f for f in os.listdir(".") if f.lower().endswith(".mp3")]
        if candidates:
            return candidates[0]
    return output


def convert_to_wav_16k_mono(src_audio_path, dst_audio_path="audio_16k_mono.wav"):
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
    model_size="medium",
    save_raw="transcription_raw.txt",
    save_translated="transcription_en.txt",
):
    batched_model = get_whisper_model(model_size)

    print("Performing batched transcription with VAD filtering...")
    segments, info = batched_model.transcribe(
        audio_path,
        batch_size=16,
        task="transcribe",
        vad_filter=True,
        language=None,
    )

    # Collect segments
    segments_list = list(segments)
    raw_text = " ".join([seg.text.strip() for seg in segments_list])
    detected_lang = info.language

    print(f"Detected language: {detected_lang}")

    # Save raw transcription
    with open(save_raw, "w", encoding="utf-8") as f:
        f.write(raw_text)
    print(f"Raw transcription saved to {save_raw}")

    # Translation if needed
    needs_translation = detected_lang.lower() not in ("en", "eng", "english")
    translated_text = raw_text

    if needs_translation:
        print("Translating to English...")
        trans_segments, _ = batched_model.transcribe(
            audio_path, batch_size=16, task="translate", vad_filter=True
        )
        translated_text = " ".join([seg.text.strip() for seg in trans_segments])

    with open(save_translated, "w", encoding="utf-8") as f:
        f.write(translated_text)
    print(f"English transcription saved to {save_translated}")

    return {
        "detected_language": detected_lang,
        "raw_transcription": raw_text,
        "translated_transcription": translated_text,
    }


def analyze_emotion_sentiment_intent(text, out_file="detailed_analysis.txt"):
    print("\n" + "=" * 60)
    print("ANALYZING TRANSCRIBED CONTENT")
    print("=" * 60)

    # Load all models (sequential to avoid conflicts)
    models = get_transformer_models()
    emotion_classifier = models.get("emotion")
    sentiment_analyzer = models.get("sentiment")
    summarizer = models.get("summarizer")
    zero_shot = models.get("zero_shot")

    # Optimized chunking
    max_chunk = 500
    text_chunks = [
        text[i : i + max_chunk]
        for i in range(0, len(text), max_chunk)
        if text[i : i + max_chunk].strip()
    ]

    # --- Emotion Analysis (Batched) ---
    print("\nEMOTION ANALYSIS:")
    emotion_scores = {}
    dominant_emotion = None

    if emotion_classifier:
        emotion_chunks = text_chunks[:6]
        try:
            results_batch = emotion_classifier(emotion_chunks)
            for results in results_batch:
                results = results if isinstance(results, list) else [results]
                for item in results:
                    lbl, sc = item["label"], float(item["score"])
                    emotion_scores[lbl] = emotion_scores.get(lbl, 0.0) + sc

            if emotion_chunks:
                for k in emotion_scores.keys():
                    emotion_scores[k] /= len(emotion_chunks)
            dominant_emotion = (
                max(emotion_scores, key=emotion_scores.get) if emotion_scores else None
            )
        except Exception as e:
            print(f"Emotion analysis error: {e}")

    # --- Sentiment Analysis (Batched) ---
    print("\nSENTIMENT ANALYSIS:")
    sentiment_totals = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
    overall_sentiment = "neutral"
    sentiment_confidence = 0.0

    if sentiment_analyzer:
        sentiment_chunks = [chunk[:512] for chunk in text_chunks[:8]]
        try:
            preds_batch = sentiment_analyzer(sentiment_chunks)
            count = 0
            for preds in preds_batch:
                for p in preds:
                    label = p["label"].lower()
                    if label in sentiment_totals:
                        sentiment_totals[label] += p["score"]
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
            seed = text[:1024] if len(text) > 200 else text
            summary_text = summarizer(
                seed, max_length=130, min_length=30, do_sample=False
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
                text[:1024], candidate_labels=candidate_intents, multi_label=False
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
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\nCOMPLETE VIDEO ANALYSIS\n" + "=" * 60 + "\n\n")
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

        f.write("\nVideo Summary:\n")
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

    # Step 1: Download audio
    print("Step 1: Downloading YouTube audio...")
    yt_audio = download_youtube_audio(YT_URL, output="yt_audio.mp3")

    # Step 2: Convert audio
    wav_16k = convert_to_wav_16k_mono(yt_audio, dst_audio_path="audio_16k_mono.wav")

    # Step 3: Transcribe with faster-whisper
    print("\nStep 2: Transcribing with batched faster-whisper...")
    results = transcribe_and_translate_whisper(
        wav_16k,
        model_size="medium",
        save_raw="transcription_raw.txt",
        save_translated="transcription_en.txt",
    )

    print("\n---- TRANSCRIPTION RESULTS ----")
    print("Detected language:", results["detected_language"])
    print("\nTranscription preview:")
    print(results["translated_transcription"][:1000])

    # Step 4: Analyze with models
    print("\nStep 3: Analyzing content...")
    analysis_results = analyze_emotion_sentiment_intent(
        results["translated_transcription"], out_file="detailed_analysis.txt"
    )

    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(f"Dominant Emotion: {analysis_results['dominant_emotion']}")
    print(f"Overall Sentiment: {analysis_results['overall_sentiment']}")
    print(f"Primary Intent: {analysis_results['primary_intent']}")
    print("\nAll results saved successfully!")
