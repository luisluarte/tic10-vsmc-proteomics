"""Listening-First Walking Audio-Paper Synthesizer & EBU R128 MP3 Masterer.

Converts `manuscripts/winner_model/winner_model_audio_script.md`—a listening-only
four-beat reformulation of `manuscripts/winner_model/winner_model.pdf`—into a
chapter-marked, outdoor-headphone-mastered (-16.0 LUFS, 192 kbps CBR, 44.1 kHz)
MP3 at `manuscripts/winner_model/winner_model_audio_paper.mp3`.

Design guarantees:
1. Automated listening-only lint check (`validate_listening_only_script`)
   rejects raw LaTeX tokens, blind visual figure/table pointers, missing
   chapters, or missing four-beat progressions.
2. Biomedical & mathematical phonetic normalizer (`normalize_for_scientific_tts`)
   prevents neural G2P acronym mangling on gene symbols and model acronyms.
3. Sample-accurate waveform assembly with raised-cosine micro-fades (12 ms),
   deliberate breath/beat/section/chapter pauses, two-pass `ffmpeg` EBU R128
   loudness normalization (-16.0 LUFS, -1.5 dBTP), and embedded ID3v2 chapters.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Any
import urllib.request

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_MD_PATH = REPO_ROOT / "manuscripts" / "winner_model" / "winner_model_audio_script.md"
OUTPUT_MP3_PATH = REPO_ROOT / "manuscripts" / "winner_model" / "winner_model_audio_paper.mp3"
AUDIT_JSON_PATH = (
    REPO_ROOT
    / "data"
    / "interim"
    / "topological_manifold"
    / "phase6_audio_paper_audit.json"
)
KOKORO_CACHE_DIR = REPO_ROOT / "data" / "external" / "tts_kokoro"

KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)

PAUSE_DURATIONS_SEC: dict[str, float] = {
    "sentence": 0.14,
    "paragraph": 0.38,
    "short": 0.40,
    "beat": 0.78,
    "section": 1.25,
    "chapter": 1.85,
}

# Deterministic exact-token biomedical & mathematical pronunciation lexicon.
# Ordered longest-first so multi-token phrases replace before substrings.
SCIENTIFIC_PHONETIC_LEXICON: tuple[tuple[str, str], ...] = (
    ("Causal-ChemCPA", "Causal Chem C P A"),
    ("Psi-transpose", "sigh transpose"),
    ("scGPT-human", "single-cell G P T human"),
    ("degradomics", "degrado-mix"),
    ("Proteolysis", "Pro-tee-ah-luh-sis"),
    ("proteolysis", "pro-tee-ah-luh-sis"),
    ("proteolytic", "pro-tee-oh-lit-ic"),
    ("covariances", "co-variances"),
    ("mitoribosomes", "mito rye-bo-somes"),
    ("mitoribosome", "mito rye-bo-some"),
    ("Proteomics", "Protee-oh-mix"),
    ("proteomics", "protee-oh-mix"),
    ("Riemannian", "Ree-mahn-ee-an"),
    ("eIF2-alpha", "E.I.F. two alpha"),
    ("Multi-Omic", "Multi-oh-mik"),
    ("multi-omic", "multi-oh-mik"),
    ("Laplacians", "lah-plah-see-ans"),
    ("covariance", "co-variance"),
    ("Degradome", "Deg-ruh-dome"),
    ("degradome", "deg-ruh-dome"),
    ("Aitchison", "eight-chih-son"),
    ("Laplacian", "lah-plah-see-an"),
    ("PXD067842", "P X D zero six seven eight four two"),
    ("GSE222318", "G S E two two two three one eight"),
    ("GSE334841", "G S E three three four eight four one"),
    ("CPX-6177", "C P X sixty-one seventy-seven"),
    ("AAA-plus", "triple-A plus"),
    ("Lyapunov", "Lee-ah-poo-nov"),
    ("STATE-OT", "State O T"),
    ("EMBL-EBI", "E M B L, E B I"),
    ("GraphSAGE", "Graph Sage"),
    ("GFlowNet", "G Flow Net"),
    ("DoRothEA", "Dorothea"),
    ("Proteome", "Protee-ome"),
    ("proteome", "protee-ome"),
    ("preprint", "pree-print"),
    ("PROTACs", "pro-tacks"),
    ("ChemCPA", "Chem C P A"),
    ("NDUFB11", "N D U F B eleven"),
    ("ALDH1L2", "A.L.D.H. one L two"),
    ("MRPL17", "M R P L seventeen"),
    ("MRPL15", "M R P L fifteen"),
    ("MRPL21", "M R P L twenty-one"),
    ("MRPS28", "M R P S twenty-eight"),
    ("MRPS23", "M R P S twenty-three"),
    ("NDUFS1", "N D U F S one"),
    ("NDUFS4", "N D U F S four"),
    ("TIMM23", "T.I.M.M. twenty-three"),
    ("TIM17A", "T.I.M. seventeen A."),
    ("NIAUFX", "N.I.A.U.F.X."),
    ("OXPHOS", "ox-foss"),
    ("Liebig", "Lee-big"),
    ("MaxLFQ", "Max L F Q"),
    ("ONC201", "O N C two-oh-one"),
    ("HK-374", "H K three-seventy-four"),
    ("TR-57", "T R fifty-seven"),
    ("TIC10", "T I C ten"),
    ("scGPT", "single-cell G P T"),
    ("APPNP", "A.P.P.N.P."),
    ("ClpXP", "C L P X P"),
    ("TIM23", "T.I.M. twenty-three"),
    ("MRPS7", "M R P S seven"),
    ("MRPL1", "M R P L one"),
    ("ETFDH", "E T F D H"),
    ("PRORP", "pro-R-P"),
    ("TACO1", "T.A.C.O. one"),
    ("mtDNA", "mitochondrial DNA"),
    ("SILAC", "sigh-lack"),
    ("L-bal", "L balance"),
    ("L-one", "L 1"),
    ("CLPP", "C L P P"),
    ("ClpP", "C L P P"),
    ("CLPX", "C L P X"),
    ("ADMM", "A.D.M.M."),
    ("FDX2", "F D X two"),
    ("PCK2", "P C K two"),
    ("ACO2", "A.C.O. two"),
    ("ETFA", "E T F A"),
    ("GCAT", "G C A T"),
    ("IDH3", "I D H three"),
    ("PECAM1", "P E C A M one"),
    ("SLC1A5", "S L C one A five"),
    ("MYH11", "M Y H eleven"),
    ("HSPA9", "H S P A nine"),
    ("HSPD1", "H S P D one"),
    ("LONP1", "L O N P one"),
    ("ECSIT", "E C S I T"),
    ("ACTA2", "A.C.T.A. two"),
    ("TAGLN", "T A G L N"),
    ("PTPRC", "P T P R C"),
    ("HDHD5", "H D H D five"),
    ("FOXO3", "F O X O three"),
    ("DDIT3", "D D I T three"),
    ("SIRT1", "S I R T one"),
    ("SESN2", "S E S N two"),
    ("WIPI1", "W I P I one"),
    ("GFM2", "G F M two"),
    ("GUF1", "G U F one"),
    ("CNN1", "C N N one"),
    ("MYLK", "M Y L K"),
    ("CD3D", "C D three D"),
    ("CD68", "C D sixty-eight"),
    ("CPS1", "C P S one"),
    ("DRD2", "D R D two"),
    ("DRD5", "D R D five"),
    ("ATF4", "A.T.F. four"),
    ("Psi", "sigh"),
    ("VSMCs", "V S M Cs"),
    ("VSMC", "V S M C"),
    ("LOOCV", "leave-one-out cross-validation"),
    ("NRMSE", "normalized root-mean-square error"),
    ("AUROC", "area under the receiver-operating curve"),
    ("SymPy", "Sym-Pie"),
    ("NCBI", "N C B I"),
    ("IEEE", "I triple E"),
    ("HIMP", "H I M P"),
    ("ODEs", "O D Es"),
    ("ODE", "O D E"),
    ("EBI", "E B I"),
    ("DIA", "D I A"),
    ("UMI", "U M I"),
    ("GEO", "G E O"),
    ("ILR", "I L R"),
    ("CLR", "C L R"),
    ("TCM", "T C M"),
    ("ISR", "I S R"),
    ("DLD", "D L D"),
    ("VWF", "V W F"),
    ("TST", "T S T"),
    ("CTH", "C T H"),
)


@dataclass(frozen=True)
class ScriptSegment:
    """Single narration paragraph or silence pause inside a chapter."""

    kind: str  # "speech" or "pause"
    text: str = ""
    pause_type: str = "paragraph"
    duration_sec: float = 0.0


@dataclass(frozen=True)
class AudioChapter:
    """Structured listening chapter parsed from markdown."""

    index: int
    title: str
    segments: tuple[ScriptSegment, ...]


def parse_audio_script_chapters(markdown_text: str) -> list[AudioChapter]:
    """Parse `winner_model_audio_script.md` into ordered chapters and segments."""
    lines = markdown_text.splitlines()
    chapters: list[AudioChapter] = []
    current_title: str | None = None
    current_segments: list[ScriptSegment] = []
    paragraph_buffer: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph_buffer
        if not paragraph_buffer:
            return
        joined = " ".join(s.strip() for s in paragraph_buffer if s.strip()).strip()
        paragraph_buffer = []
        if joined:
            current_segments.append(ScriptSegment(kind="speech", text=joined))

    chapter_pat = re.compile(r"^##\s+(Chapter\s+\d+\s*:\s*.+)$")
    subhead_pat = re.compile(r"^###\s+(.+)$")
    pause_pat = re.compile(r"^<!--\s*pause:\s*(short|beat|section|chapter)\s*-->$")
    comment_pat = re.compile(r"^<!--.*-->$")

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            flush_paragraph()
            continue
        if line.startswith("# ") and not line.startswith("## "):
            # Top-level document title; spoken naturally in Chapter 0 opening.
            continue

        m_chap = chapter_pat.match(line)
        if m_chap:
            flush_paragraph()
            if current_title is not None:
                chapters.append(
                    AudioChapter(
                        index=len(chapters),
                        title=current_title,
                        segments=tuple(current_segments),
                    )
                )
            current_title = m_chap.group(1).strip()
            current_segments = []
            continue

        m_sub = subhead_pat.match(line)
        if m_sub:
            flush_paragraph()
            sub_spoken = m_sub.group(1).strip()
            if not sub_spoken.endswith((".", "!", "?")):
                sub_spoken += "."
            current_segments.append(ScriptSegment(kind="speech", text=sub_spoken))
            current_segments.append(
                ScriptSegment(
                    kind="pause",
                    pause_type="short",
                    duration_sec=PAUSE_DURATIONS_SEC["short"],
                )
            )
            continue

        m_pause = pause_pat.match(line)
        if m_pause:
            flush_paragraph()
            p_kind = m_pause.group(1)
            current_segments.append(
                ScriptSegment(
                    kind="pause",
                    pause_type=p_kind,
                    duration_sec=PAUSE_DURATIONS_SEC[p_kind],
                )
            )
            continue

        if comment_pat.match(line):
            continue

        paragraph_buffer.append(line)

    flush_paragraph()
    if current_title is not None:
        chapters.append(
            AudioChapter(
                index=len(chapters),
                title=current_title,
                segments=tuple(current_segments),
            )
        )
    return chapters


def validate_listening_only_script(markdown_text: str) -> dict[str, Any]:
    """Verify the audio script obeys strict listening-only quality invariants."""
    chapters = parse_audio_script_chapters(markdown_text)
    if len(chapters) != 6:
        raise ValueError(f"Expected 6 chapters (Chapters 0..5), found {len(chapters)}")

    spoken_blocks: list[str] = []
    for ch in chapters:
        for seg in ch.segments:
            if seg.kind == "speech":
                spoken_blocks.append(seg.text)
    full_spoken = "\n".join(spoken_blocks)

    # 1. Zero raw LaTeX commands, math dollar signs, braces, or code underscores
    forbidden_latex_patterns = [
        (r"\$", "Raw LaTeX math '$' delimiter"),
        (r"\\[a-zA-Z]+", "Raw LaTeX backslash macro"),
        (r"[{}]", "Raw curly braces"),
        (r"_", "Raw underscore identifier"),
    ]
    for pat, desc in forbidden_latex_patterns:
        m = re.search(pat, full_spoken)
        if m:
            raise ValueError(f"Listening-only lint failed ({desc}): '{m.group(0)}'")

    # 2. Zero blind visual pointers ("Figure 1", "Table 2", "Fig.", "Eq. (")
    forbidden_visual_patterns = [
        (r"\bFigure\s+\d+\b", "Blind visual 'Figure N' pointer"),
        (r"\bFig\.\s*\d*", "Blind visual 'Fig.' pointer"),
        (r"\bTable\s+\d+\b", "Blind visual 'Table N' pointer"),
        (r"\bEq\.\s*\(?\d+", "Blind visual 'Eq. (N)' pointer"),
        (r"\bEquation\s+\(?\d+", "Blind visual 'Equation N' pointer"),
    ]
    for pat, desc in forbidden_visual_patterns:
        m = re.search(pat, full_spoken, flags=re.IGNORECASE)
        if m:
            raise ValueError(f"Listening-only lint failed ({desc}): '{m.group(0)}'")

    # 3. Four-beat pedagogical coverage across the script
    lower_spoken = full_spoken.lower()
    beat_counts = {
        "problem_to_solve": len(re.findall(r"problem to solve|problem we set out to solve", lower_spoken)),
        "rationale": len(re.findall(r"\brationale\b", lower_spoken)),
        "intuitive": len(re.findall(r"\bintuitive\b|\bintuition\b", lower_spoken)),
        "formal": len(re.findall(r"\bformal\b|\bformally\b", lower_spoken)),
    }
    for beat_key, count in beat_counts.items():
        if count < 10:
            raise ValueError(
                f"Expected >= 10 four-beat occurrences of '{beat_key}', found {count}"
            )

    word_count = len(full_spoken.split())
    if not (2100 <= word_count <= 5000):
        raise ValueError(
            f"Word count {word_count} outside empirically calibrated 22-46 min Kokoro window [2100, 5000]"
        )

    return {
        "num_chapters": len(chapters),
        "chapter_titles": [ch.title for ch in chapters],
        "spoken_paragraph_count": len(spoken_blocks),
        "spoken_word_count": word_count,
        "four_beat_occurrences": beat_counts,
    }


def normalize_for_scientific_tts(text: str) -> str:
    """Transform clean markdown prose into phonetically unambiguous TTS input."""
    out = text.strip()
    # Strip markdown emphasis asterisks while preserving inner text
    out = re.sub(r"\*+([^*]+)\*+", r"\1", out)
    # Give em-dashes comfortable spoken pause spacing
    out = out.replace("—", ", ")
    out = out.replace("--", ", ")

    # Apply word-boundary exact replacements for biomedical/math acronyms
    for token, phonetic in SCIENTIFIC_PHONETIC_LEXICON:
        pattern = r"(?<![A-Za-z0-9])" + re.escape(token) + r"(?![A-Za-z0-9])"
        out = re.sub(pattern, phonetic, out)

    # Collapse duplicate periods when a dotted acronym ends a sentence
    out = re.sub(r"\.{2,}", ".", out)
    # Collapse any duplicate whitespace
    out = re.sub(r"\s+", " ", out).strip()
    return out


def split_paragraph_into_breath_units(text: str, max_chars: int = 280) -> list[str]:
    """Split a paragraph on sentence boundaries so each TTS call stays well below
    Kokoro's 510-phoneme window and preserves natural sentence breathing."""
    sent_split_pat = r"(?:(?<!\.[A-Z]\.)(?<!\s[A-Z]\.)(?<=[.!?])\s+|(?<=\.[A-Z]\.)\s+(?=[A-Z]))"
    sentences = [s.strip() for s in re.split(sent_split_pat, text) if s.strip()]
    units: list[str] = []
    current = ""
    for sent in sentences:
        if len(sent) > max_chars:
            if current:
                units.append(current)
                current = ""
            # Split extra-long sentences gently on commas/semicolons near midpoint
            clauses = [c.strip() for c in re.split(r"(?<=[,;:])\s+", sent) if c.strip()]
            clause_buf = ""
            for cl in clauses:
                if not clause_buf:
                    clause_buf = cl
                elif len(clause_buf) + 1 + len(cl) <= max_chars:
                    clause_buf = f"{clause_buf} {cl}"
                else:
                    units.append(clause_buf)
                    clause_buf = cl
            if clause_buf:
                units.append(clause_buf)
            continue

        if not current:
            current = sent
        elif len(current) + 1 + len(sent) <= max_chars:
            current = f"{current} {sent}"
        else:
            units.append(current)
            current = sent
    if current:
        units.append(current)
    return units


def apply_cosine_micro_fade(samples: np.ndarray, sample_rate: int, fade_ms: float = 12.0) -> np.ndarray:
    """Apply smooth raised-cosine fade-in/out to eliminate boundary clicks."""
    arr = np.asarray(samples, dtype=np.float32).copy()
    n_fade = int(round(sample_rate * (fade_ms / 1000.0)))
    if arr.size < 2 * n_fade or n_fade <= 1:
        return arr
    t = np.linspace(0.0, np.pi, n_fade, dtype=np.float32)
    fade_in = 0.5 * (1.0 - np.cos(t))
    fade_out = fade_in[::-1]
    arr[:n_fade] *= fade_in
    arr[-n_fade:] *= fade_out
    return arr


def ensure_kokoro_assets(cache_dir: Path = KOKORO_CACHE_DIR) -> tuple[Path, Path]:
    """Ensure `kokoro-v1.0.onnx` and `voices-v1.0.bin` exist locally."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = cache_dir / "kokoro-v1.0.onnx"
    voices_path = cache_dir / "voices-v1.0.bin"

    for url, dst, min_bytes in (
        (KOKORO_MODEL_URL, model_path, 300_000_000),
        (KOKORO_VOICES_URL, voices_path, 20_000_000),
    ):
        if not dst.exists() or dst.stat().st_size < min_bytes:
            print(f"[Kokoro] Downloading {dst.name} from {url} ...", flush=True)
            tmp_dst = dst.with_suffix(dst.suffix + ".part")
            urllib.request.urlretrieve(url, tmp_dst)
            if tmp_dst.stat().st_size < min_bytes:
                raise RuntimeError(
                    f"Downloaded {dst.name} too small: {tmp_dst.stat().st_size} bytes"
                )
            tmp_dst.replace(dst)
    return model_path, voices_path


def _extract_loudnorm_json(stderr_text: str) -> dict[str, Any]:
    """Extract the trailing JSON block printed by ffmpeg's `loudnorm` filter."""
    matches = re.findall(r"\{\s*\"input_i\"[\s\S]*?\}", stderr_text)
    if not matches:
        raise RuntimeError(f"Could not parse ffmpeg loudnorm JSON:\n{stderr_text[-800:]}")
    return json.loads(matches[-1])


def _escape_ffmetadata(val: str) -> str:
    """Escape special characters required by FFmpeg FFMETADATA1 format."""
    out = val.replace("\\", "\\\\")
    for ch in ("=", ";", "#", "\n"):
        out = out.replace(ch, "\\" + ch)
    return out


def build_ffmetadata_chapters(
    chapter_timings: list[dict[str, Any]],
) -> str:
    """Construct FFMETADATA1 header with ID3v2 chapter markers in milliseconds."""
    lines = [
        ";FFMETADATA1",
        "title=" + _escape_ffmetadata(
            "Post-Translational Topological Compositional Manifolds (winner_model) — Audio-Paper"
        ),
        "artist=" + _escape_ffmetadata(
            "Open-Science Quantitative Proteomics & Compositional Geometry Team"
        ),
        "album=" + _escape_ffmetadata("Quantitative Proteomics Audio-Paper Archive"),
        "genre=Science / Quantitative Biology",
        "",
    ]
    for ch in chapter_timings:
        start_ms = int(round(float(ch["start_sec"]) * 1000.0))
        end_ms = int(round(float(ch["end_sec"]) * 1000.0))
        lines.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={start_ms}",
                f"END={end_ms}",
                "title=" + _escape_ffmetadata(str(ch["title"])),
                "",
            ]
        )
    return "\n".join(lines)


def synthesize_and_master_audio_paper(
    script_path: Path = SCRIPT_MD_PATH,
    output_mp3_path: Path = OUTPUT_MP3_PATH,
    audit_json_path: Path = AUDIT_JSON_PATH,
    voice: str = "af_heart",
    speed: float = 1.24,
) -> dict[str, Any]:
    """Synthesize full audio-paper via Kokoro-82M and master to -16 LUFS MP3."""
    import soundfile as sf  # imported lazily so `.venv` unit tests need zero extras
    from kokoro_onnx import Kokoro

    t0 = time.time()
    markdown_text = script_path.read_text(encoding="utf-8")
    lint_report = validate_listening_only_script(markdown_text)
    chapters = parse_audio_script_chapters(markdown_text)

    model_path, voices_path = ensure_kokoro_assets()
    print(f"[Kokoro] Loading {model_path.name} (voice={voice}, speed={speed}) ...", flush=True)
    kokoro = Kokoro(str(model_path), str(voices_path))

    sample_rate: int = 24000
    waveform_chunks: list[np.ndarray] = []
    total_samples: int = 0
    chapter_timings: list[dict[str, Any]] = []
    utterance_count: int = 0

    def append_silence(sec: float) -> None:
        nonlocal total_samples
        n_sil = int(round(sec * sample_rate))
        if n_sil > 0:
            waveform_chunks.append(np.zeros(n_sil, dtype=np.float32))
            total_samples += n_sil

    # Gentle 0.35s lead-in silence before Chapter 0
    append_silence(0.35)

    for ch in chapters:
        ch_start_sec = total_samples / float(sample_rate)
        print(f"[Synthesizing] {ch.title} (starts at {ch_start_sec/60.0:.2f} min) ...", flush=True)

        for seg in ch.segments:
            if seg.kind == "pause":
                append_silence(seg.duration_sec)
                continue

            norm_text = normalize_for_scientific_tts(seg.text)
            units = split_paragraph_into_breath_units(norm_text, max_chars=280)
            for u_idx, unit in enumerate(units):
                samples, sr = kokoro.create(
                    unit,
                    voice=voice,
                    speed=speed,
                    lang="en-us",
                )
                if utterance_count == 0:
                    sample_rate = int(sr)
                pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
                # Trim excessive leading/trailing dead air from vocoder while keeping natural tail
                active = np.flatnonzero(np.abs(pcm) > 8e-4)
                if active.size > 0:
                    pad = int(0.03 * sample_rate)
                    lo = max(0, int(active[0]) - pad)
                    hi = min(pcm.size, int(active[-1]) + pad)
                    pcm = pcm[lo:hi]
                pcm = apply_cosine_micro_fade(pcm, sample_rate, fade_ms=12.0)
                waveform_chunks.append(pcm)
                total_samples += int(pcm.size)
                utterance_count += 1

                if u_idx + 1 < len(units):
                    append_silence(PAUSE_DURATIONS_SEC["sentence"])

            append_silence(PAUSE_DURATIONS_SEC["paragraph"])

        ch_end_sec = total_samples / float(sample_rate)
        chapter_timings.append(
            {
                "index": ch.index,
                "title": ch.title,
                "start_sec": round(ch_start_sec, 3),
                "end_sec": round(ch_end_sec, 3),
                "duration_sec": round(ch_end_sec - ch_start_sec, 3),
            }
        )

    # Gentle 0.80s tail fade/silence at conclusion
    append_silence(0.80)
    if chapter_timings:
        chapter_timings[-1]["end_sec"] = round(total_samples / float(sample_rate), 3)
        chapter_timings[-1]["duration_sec"] = round(
            chapter_timings[-1]["end_sec"] - chapter_timings[-1]["start_sec"], 3
        )

    full_waveform = np.concatenate(waveform_chunks).astype(np.float32)
    raw_duration_sec = float(full_waveform.size) / float(sample_rate)
    print(
        f"[Kokoro] Synthesized {utterance_count} breath units -> "
        f"{raw_duration_sec/60.0:.2f} minutes ({raw_duration_sec:.1f}s) at {sample_rate} Hz.",
        flush=True,
    )

    audit_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_mp3_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = audit_json_path.parent / "_tmp_winner_model_raw_24k.wav"
    tmp_meta = audit_json_path.parent / "_tmp_winner_model_ffmetadata.txt"

    try:
        sf.write(str(tmp_wav), full_waveform, sample_rate, subtype="FLOAT")
        tmp_meta.write_text(build_ffmetadata_chapters(chapter_timings), encoding="utf-8")

        pre_chain = (
            "highpass=f=70,"
            "acompressor=threshold=-21dB:ratio=2.2:attack=15:release=250:makeup=2dB"
        )
        # Pass 1: Measure exact EBU R128 loudness stats
        print("[FFmpeg] Pass 1/2: Measuring EBU R128 loudness profile ...", flush=True)
        pass1_cmd = [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-i",
            str(tmp_wav),
            "-af",
            f"{pre_chain},loudnorm=I=-16.0:TP=-1.5:LRA=7.0:print_format=json",
            "-f",
            "null",
            "-",
        ]
        p1 = subprocess.run(pass1_cmd, capture_output=True, text=True, check=True)
        ln_p1 = _extract_loudnorm_json(p1.stderr)

        # Pass 2: Apply linear two-pass loudnorm, embed ID3v2 chapters, encode 192k MP3
        print("[FFmpeg] Pass 2/2: Mastering -16.0 LUFS chaptered 192 kbps MP3 ...", flush=True)
        loudnorm_p2 = (
            f"loudnorm=I=-16.0:TP=-1.5:LRA=7.0:linear=true:"
            f"measured_I={ln_p1['input_i']}:"
            f"measured_TP={ln_p1['input_tp']}:"
            f"measured_LRA={ln_p1['input_lra']}:"
            f"measured_thresh={ln_p1['input_thresh']}:"
            f"offset={ln_p1['target_offset']}:"
            f"print_format=json"
        )
        pass2_cmd = [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-i",
            str(tmp_wav),
            "-i",
            str(tmp_meta),
            "-map",
            "0:a:0",
            "-map_metadata",
            "1",
            "-map_chapters",
            "1",
            "-id3v2_version",
            "3",
            "-af",
            f"{pre_chain},{loudnorm_p2},aresample=44100",
            "-ar",
            "44100",
            "-ac",
            "1",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(output_mp3_path),
        ]
        subprocess.run(pass2_cmd, capture_output=True, text=True, check=True)
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink()
        if tmp_meta.exists():
            tmp_meta.unlink()

    # Post-mastering verification via ffprobe + loudnorm measurement on final MP3
    probe_cmd = [
        "ffprobe",
        "-hide_banner",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-show_chapters",
        "-of",
        "json",
        str(output_mp3_path),
    ]
    probe_res = subprocess.run(probe_cmd, capture_output=True, text=True, check=True)
    probe_json = json.loads(probe_res.stdout)

    verify_ln_cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(output_mp3_path),
        "-af",
        "loudnorm=I=-16.0:TP=-1.5:LRA=7.0:print_format=json",
        "-f",
        "null",
        "-",
    ]
    v_ln = subprocess.run(verify_ln_cmd, capture_output=True, text=True, check=True)
    final_ln = _extract_loudnorm_json(v_ln.stderr)

    final_duration_sec = float(probe_json["format"]["duration"])
    mp3_size_bytes = output_mp3_path.stat().st_size
    elapsed_sec = time.time() - t0

    audit_payload: dict[str, Any] = {
        "script_path": str(script_path.relative_to(REPO_ROOT)),
        "output_mp3_path": str(output_mp3_path.relative_to(REPO_ROOT)),
        "tts_engine": "Kokoro-82M v1.0 ONNX (kokoro-onnx)",
        "voice": voice,
        "speed": speed,
        "lint_report": lint_report,
        "utterance_breath_units": utterance_count,
        "duration_seconds": round(final_duration_sec, 3),
        "duration_minutes": round(final_duration_sec / 60.0, 2),
        "mp3_size_bytes": mp3_size_bytes,
        "mp3_size_mb": round(mp3_size_bytes / (1024.0 * 1024.0), 2),
        "sample_rate_hz": int(probe_json["streams"][0]["sample_rate"]),
        "channels": int(probe_json["streams"][0]["channels"]),
        "bit_rate_bps": int(probe_json["format"]["bit_rate"]),
        "measured_final_lufs": float(final_ln["input_i"]),
        "measured_final_true_peak_dbtp": float(final_ln["input_tp"]),
        "measured_final_lra_lu": float(final_ln["input_lra"]),
        "embedded_chapter_count": len(probe_json.get("chapters", [])),
        "chapters": chapter_timings,
        "wall_clock_synthesis_seconds": round(elapsed_sec, 2),
    }
    audit_json_path.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    print(
        f"[Done] Wrote {output_mp3_path} "
        f"({audit_payload['duration_minutes']:.2f} min, {audit_payload['mp3_size_mb']:.2f} MB, "
        f"{audit_payload['measured_final_lufs']:.2f} LUFS, "
        f"{audit_payload['embedded_chapter_count']} chapters) in {elapsed_sec:.1f}s.",
        flush=True,
    )
    return audit_payload


if __name__ == "__main__":
    synthesize_and_master_audio_paper()
