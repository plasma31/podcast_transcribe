# Podcast Corpus Construction and Topic Modelling

_Companion repository documentation for the Master's thesis "Domain-Adaptive BERT Pretraining on Podcast Transcripts for Downstream Understanding Topics" (Hochschule Fulda, Department of Applied Computer Science). This README follows the same chapter structure as the thesis ([`thesis/thesis.tex`](thesis/thesis.tex)): the thesis is the full account, this README is the concise, directly executable one._

## Installation

The project uses one Python environment for audio acquisition and processing and another for chunking and topic modelling.

### System requirements

- Linux and Python 3.12 were used for the recorded runs.
- FFmpeg must be available on `PATH`.
- Internet access is required for initial packages and model weights.
- Stage 2 requires access to the gated pyannote models.
- A CUDA-capable GPU is strongly recommended for the full corpus; CPU execution remains possible.
- Keep at least two environments because the transcription and BERTopic stacks use different recorded PyTorch families.

```bash
git clone https://github.com/plasma31/podcast_transcribe.git
cd podcast_transcribe

# Ubuntu or Debian
sudo apt update
sudo apt install -y ffmpeg python3.12 python3.12-venv

ffmpeg -version
python3.12 --version
```

### Environment A: acquisition and transcription

The clean dependency entry point is [`requirements.base.txt`](requirements.base.txt). Install the PyTorch family noted in that file before the remaining dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

# CUDA 12.8. Use the PyTorch CPU index on a CPU-only machine.
python -m pip install \
  torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r requirements.base.txt
python -m pip check
python pipeline/batch_podcast_runner.py --help
```

### pyannote access

Accept the conditions for [`pyannote/segmentation-3.0`](https://huggingface.co/pyannote/segmentation-3.0) and [`pyannote/speaker-diarization-3.1`](https://huggingface.co/pyannote/speaker-diarization-3.1), then expose a Hugging Face read token in the current shell:

```bash
export PYANNOTE_TOKEN="hf_replace_with_your_read_token"
```

[`batch_podcast_runner.py`](pipeline/batch_podcast_runner.py#L398) also accepts `HF_TOKEN` or `HUGGINGFACE_TOKEN`. Tokens must not be written into source files or committed.

### Environment B: chunking and topic modelling

The complete recorded snapshot is [`requirements.venv_bertopic.txt`](requirements.venv_bertopic.txt). The following installation contains the dependencies used for chunk construction, embeddings, and BERTopic modelling:

```bash
deactivate
python3.12 -m venv .venv_bertopic
source .venv_bertopic/bin/activate
python -m pip install --upgrade pip setuptools wheel

# CUDA 11.8. Use the PyTorch CPU index on a CPU-only machine.
python -m pip install \
  torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 \
  --index-url https://download.pytorch.org/whl/cu118

python -m pip install \
  bertopic==0.17.4 \
  gensim \
  hdbscan==0.8.42 \
  names-dataset==3.3.1 \
  pandas \
  plotly==6.7.0 \
  pyarrow \
  safetensors \
  sentence-transformers==3.4.1 \
  stopwordsiso==0.6.1 \
  umap-learn==0.5.12

python -m pip check
python pipeline/run_bertopic_from_manifest.py --help
python pipeline/greedy_grid_search_bertopic_from_chunks.py --help
```

`gensim` is optional for ordinary BERTopic training. It is included here because [`compute_coherence()`](pipeline/greedy_grid_search_bertopic_from_chunks.py#L668) uses it during model comparison.

Every command in this README uses local filesystem paths. S3 retains copies of large outputs but is not an input to any processing stage.

## Table of contents

1. [Introduction](#1-introduction)
2. [Related Work](#2-related-work)
3. [Research Design and Dataset](#3-research-design-and-dataset)
4. [Theoretical Foundation](#4-theoretical-foundation)
5. [Pipeline Architecture and Design](#5-pipeline-architecture-and-design)
6. [Implementation and Realisation](#6-implementation-and-realisation)
7. [Results and Evaluation](#7-results-and-evaluation)
8. [Discussion, Limitations, and Ethics](#8-discussion-limitations-and-ethics)
9. [Conclusion and Future Work](#9-conclusion-and-future-work)
10. [References](#references)
11. [Appendix A: repository catalogue](#appendix-a-repository-catalogue)

## List of figures

- [Figure 1. From chunk text to a topic description](#figure-1)
- [Figure 2. End-to-end system architecture](#figure-2)
- [Figure 3. Transcription and speaker-alignment sequence](#figure-3)
- [Figure 4. Construction of one modelling chunk](#figure-4)
- [Figure 5. Detected episode languages](#figure-5)
- [Figure 6. Detected speakers per episode](#figure-6)
- [Figure 7. Chunk length distribution](#figure-7)
- [Figure 8. Chunks by pitch-based category](#figure-8)
- [Figure 9. Outlier rate across documented BERTopic runs](#figure-9)
- [Figure 10. Topic count across documented BERTopic runs](#figure-10)
- [Figure 11. Baseline topic-size distribution](#figure-11)
- [Figure 12. Twenty largest baseline topics](#figure-12)

## List of tables

- [Table 1. Corpus coverage and attrition](#table-1)
- [Table 2. Data levels in the corpus](#table-2)
- [Table 3. Files available in this checkout](#table-3)
- [Table 4. Functional and research requirements](#table-4)
- [Table 5. Stage 2 manifest schema](#table-5)
- [Table 6. Pitch aggregation parameters](#table-6)
- [Table 7. Pitch-based categories](#table-7)
- [Table 8. Stage 2 episode schema](#table-8)
- [Table 9. Stage 2 segment schema](#table-9)
- [Table 10. Stage 3 output files](#table-10)
- [Table 11. Chunk-construction parameters](#table-11)
- [Table 12. Chunk schema](#table-12)
- [Table 13. Selected baseline BERTopic configuration](#table-13)
- [Table 14. Principal model outputs](#table-14)
- [Table 15. Corpus snapshot](#table-15)
- [Table 16. Configurations of the documented runs](#table-16)
- [Table 17. Documented BERTopic results](#table-17)
- [Table 18. Headline results of the selected configuration](#table-18)

## List of listings

- [Listing 1. Stable episode identifier](#listing-1)
- [Listing 2. Maximum-overlap speaker assignment](#listing-2)
- [Listing 3. Prepare the included Stage 2 manifest for Stage 3](#listing-3)
- [Listing 4. Chunk-closing conditions](#listing-4)
- [Listing 5. Stable chunk identifier](#listing-5)
- [Listing 6. Embedding-cache identity](#listing-6)

## Abbreviations

Every abbreviation is written out at its first occurrence in the text; after that, only the short form is used.

| Abbreviation | Meaning in this project                                                                      |
| ------------ | -------------------------------------------------------------------------------------------- |
| AI           | Artificial Intelligence                                                                      |
| AoIR         | Association of Internet Researchers                                                          |
| API          | Application Programming Interface                                                            |
| ASR          | Automatic Speech Recognition                                                                 |
| BERT         | Bidirectional Encoder Representations from Transformers                                      |
| CLI          | Command-Line Interface                                                                       |
| CPU          | Central Processing Unit                                                                      |
| CSV          | Comma-Separated Values                                                                       |
| c-TF-IDF     | Class-based Term Frequency–Inverse Document Frequency                                        |
| CUDA         | Compute Unified Device Architecture (NVIDIA GPU computing platform)                          |
| EDPB         | European Data Protection Board                                                               |
| F0           | Fundamental frequency, used here as a summary of vocal pitch                                 |
| GDPR         | General Data Protection Regulation                                                           |
| GPU          | Graphics Processing Unit                                                                     |
| HDBSCAN      | Hierarchical Density-Based Spatial Clustering of Applications with Noise                     |
| HTML         | HyperText Markup Language                                                                    |
| IFSW         | International Federation of Social Workers                                                   |
| IQR          | Interquartile Range                                                                          |
| JSON         | JavaScript Object Notation                                                                   |
| LDA          | Latent Dirichlet Allocation                                                                  |
| NLP          | Natural Language Processing                                                                  |
| RAG          | Retrieval-Augmented Generation                                                               |
| RSS          | Really Simple Syndication (podcast feed format)                                              |
| S3           | Amazon Simple Storage Service; object storage used only for retained copies of large outputs |
| SBERT        | Sentence-BERT                                                                                |
| SHA-1        | Secure Hash Algorithm 1, used for deterministic identifiers and cache keys                   |
| SPoRC        | Structured Podcast Research Corpus                                                           |
| TF-IDF       | Term Frequency–Inverse Document Frequency                                                    |
| UMAP         | Uniform Manifold Approximation and Projection                                                |
| URL          | Uniform Resource Locator                                                                     |
| UTC          | Coordinated Universal Time                                                                   |

## Glossary

Plain-language definitions of the recurring terms, in alphabetical order.

| Term                       | Meaning                                                                                                                                                                  |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| BERTopic                   | A topic-modelling method that combines sentence embeddings, UMAP, HDBSCAN, and c-TF-IDF to find groups of similar documents and describe them with characteristic words. |
| Chunk                      | A group of consecutive transcript segments from one episode, usually spoken by one speaker and limited in length. One chunk is one document for the topic model.         |
| Coherence                  | A measure of how well the top words of a topic belong together. Higher coherence usually means the topic is easier to interpret.                                         |
| Corpus                     | The complete collection of material under study; here, all processed podcast episodes and the texts derived from them.                                                   |
| Diarization                | The automatic estimation of _when different voices are active_ in a recording. It produces anonymous speaker labels, not names.                                          |
| Document                   | One unit of text handed to the topic model. In this project, one document is one chunk — not a PDF, a file, or a whole episode.                                          |
| Embedding                  | A list of numbers that represents the meaning of a text. Texts with similar meaning receive number lists that are close to each other.                                   |
| Enclosure                  | The entry inside a podcast feed that carries the direct link to the audio file of an episode.                                                                            |
| Episode                    | One published audio file of a podcast show.                                                                                                                              |
| Fundamental frequency (F0) | The physical pitch of a voice, measured in Hertz. Lower values sound deeper; higher values sound brighter.                                                               |
| fyyd                       | A public podcast directory with a free API. The pipeline uses it to find podcasts and list their episodes; the audio itself stays on the publishers' servers.            |
| Grid search                | A systematic way of trying out combinations of model settings and comparing the results.                                                                                 |
| Hallucination              | Text that a speech-recognition model invents even though nobody said it, for example during music or silence.                                                            |
| Manifest                   | The central ledger table of the pipeline: one row per discovered episode with its status, attempt count, errors, timestamps, and output file paths.                      |
| Outlier (topic −1)         | A chunk that the clustering step could not confidently place in any topic. Outliers are kept visible instead of being forced into topics.                                |
| Parquet                    | A column-oriented file format for tables. It is compact, typed, and fast to read for analysis, which makes it well suited for large research datasets.                   |
| Pipeline                   | The chain of automated steps that leads from downloaded audio to topic tables.                                                                                           |
| RSS feed                   | A machine-readable list of a podcast's episodes, including titles and audio links.                                                                                       |
| Segment                    | One Whisper timing unit: a start time, an end time, and the words recognised in between. In this pipeline each segment additionally carries the speaker selected for it. |
| Speaker label              | An anonymous tag such as `SPEAKER_00` produced by diarization. It is only meaningful within one episode and never identifies a person.                                   |
| Stopword                   | A very common word (such as "and" or "aber") that is removed before topic words are computed, because it appears everywhere and describes nothing specific.              |
| Token                      | The small sub-word unit that a language model actually reads. A long word can consist of several tokens.                                                                 |
| Topic                      | A group of chunks with similar content, together with the words that distinguish this group from the rest of the corpus.                                                 |
| Transcript                 | The text version of spoken audio.                                                                                                                                        |

# 1. Introduction

## 1.1 Motivation

A podcast is a series of audio episodes that anyone can publish and anyone can subscribe to. In social work, German-language podcasts now discuss counselling, youth welfare, family support, mental health, volunteering, church-based social services, and the profession itself. These conversations are a public and professional space in which social work is explained, questioned, and made visible [[15]](#ref-15) [[16]](#ref-16) [[17]](#ref-17) — but nobody yet has an empirical picture of what they actually talk about.

The obstacle is technical. Podcasts are audio, not text, and they are distributed across many hosting services through feeds of uneven quality. Before any text analysis can start, a researcher must find the feeds, download the audio, keep the metadata, turn speech into text, work out who is speaking, connect text and speakers, and store everything in inspectable files. The Structured Podcast Research Corpus (SPoRC) project describes exactly this fragmentation as the central obstacle to large-scale podcast research [[1]](#ref-1).

## 1.2 Problem statement

Two connected problems organise the work. The first is an **engineering problem**: how can roughly 4,500 podcast episodes become a structured, machine-readable, speaker-attributed text collection — reproducibly, fault-tolerantly, and resumably? Transcription alone does not solve it. Whisper returns timestamped text but does not identify speakers [[2]](#ref-2). pyannote estimates speaker turns but produces no text and no real identities [[3]](#ref-3). Their time boundaries are computed independently and must be reconciled afterwards, and long processing runs fail in many small ways that must not destroy previous work.

The second is an **analytical problem**: once the collection exists, what thematic landscape appears when an unsupervised topic model is applied to speaker-attributed transcript chunks? There are no predefined categories and no labels, so the project uses BERTopic [[7]](#ref-7) for topic discovery rather than classification.

## 1.3 Research questions

1. How can a reproducible podcast-analysis pipeline be designed that transforms distributed audio files into episode-level, segment-level, and chunk-level research artefacts?
2. How can speech recognition, speaker diarization, temporal matching, and acoustic pitch estimation be combined without overclaiming speaker identity?
3. Which BERTopic configuration provides the most interpretable baseline for German-language conversational podcast transcripts under constrained hardware?
4. Which topics are recovered from the resulting corpus, and how should the high share of outlier documents be interpreted?
5. What are the methodological limits of using automatically transcribed, diarized, and acoustically labelled podcast data for social-work research?

## 1.4 Contributions

The repository contributes the following implemented components:

1. a fyyd-based acquisition workflow driven by a documented podcast list [[9]](#ref-9);
2. a persistent episode manifest with attempt and failure history, so interrupted work resumes without loss;
3. assignment of each Whisper transcript segment to the pyannote speaker interval with the greatest time overlap;
4. optional per-speaker pitch summaries in which the underlying measurements (`f0_median_hz`, `voiced_ratio`, `f0_iqr_hz`, `gender_confidence`) are retained next to the simplified category;
5. deterministic, usually speaker-consistent document construction;
6. reusable semantic embeddings for controlled BERTopic experiments;
7. structured Parquet tables for episodes, transcript segments, chunks, and topic results, all connected by stable identifiers;
8. eight documented BERTopic runs on the complete corpus, and simple tools to check and compare them.

## 1.5 Scope

The code implements an offline batch research workflow, and the analysis is topic discovery, not classification. Speaker labels are anonymous and episode-local: `SPEAKER_00` in one episode and `SPEAKER_00` in another are unrelated, and no label identifies a person. Perceived vocal gender is derived from voice pitch and is never a statement about identity. The project does not fine-tune or further pretrain a BERT-style classifier (that is future work building on this corpus), and does not provide a search interface, persistent cross-episode speaker identity, human transcript correction, or automatic object-storage synchronisation. The RSS and Podigee download scripts remain supporting experiments, not the primary acquisition path.

## 1.6 Structure of this document

- Chapter [2 — Related Work](#2-related-work): the research fields the pipeline builds on.
- Chapter [3 — Research Design and Dataset](#3-research-design-and-dataset): the research design, the data source, and the dataset.
- Chapter [4 — Theoretical Foundation](#4-theoretical-foundation): each model used and why it was chosen.
- Chapter [5 — Pipeline Architecture and Design](#5-pipeline-architecture-and-design): the architecture and its design principles.
- Chapter [6 — Implementation and Realisation](#6-implementation-and-realisation): the four stages with commands, schemas, and examples.
- Chapter [7 — Results and Evaluation](#7-results-and-evaluation): the results and their evaluation.
- Chapter [8 — Discussion, Limitations, and Ethics](#8-discussion-limitations-and-ethics): findings, limitations, and ethics.
- Chapter [9 — Conclusion and Future Work](#9-conclusion-and-future-work): conclusion and outlook.
- [Appendix A](#appendix-a-repository-catalogue): the repository, mapped file by file.

# 2. Related Work

**Podcasts as a research object.** Media research treats podcasting as a medium of its own — openly publishable, increasingly professional, and different from radio in production and listening [[10]](#ref-10) [[11]](#ref-11). Listening keeps growing in large Western markets [[12]](#ref-12) [[13]](#ref-13). For computational work the audio-first nature is the barrier: speech recognition must come first, and it introduces errors that downstream models inherit [[18]](#ref-18).

**Structured podcast corpora.** The Spotify Podcasts Dataset (100,000 English episodes with transcripts) demonstrated the value of large spoken-document collections [[14]](#ref-14). SPoRC goes further: over one million English transcripts enriched with metadata, speaker turns, audio features, and inferred roles — podcasts treated as structured multimodal data [[1]](#ref-1). This project adopts that philosophy at a much smaller, German-language, domain-specific scale.

**Podcasts and social work.** Social-work education research shows podcasts acting as genuine channels of professional knowledge and co-produced learning [[15]](#ref-15) [[16]](#ref-16) [[17]](#ref-17). What is missing is an empirical map of the themes in such podcasts — the gap this project addresses.

**Automatic Speech Recognition (ASR).** Modern ASR systems are neural networks trained on very large audio-text collections; Whisper was trained on about 680,000 hours and transcribes many languages with timestamps [[2]](#ref-2). The field also documents the failure modes that matter here: hallucinated text during music or silence, repeated phrases, and unequal reliability across speech communities [[18]](#ref-18).

**Speaker diarization.** Diarization answers _when which voice_ speaks, producing anonymous labels. The open-source pyannote toolkit is the standard framework [[19]](#ref-19), with benchmarked pipeline releases [[3]](#ref-3). Its limits — fragmented voices, overlap errors, phantom speakers from jingles — are well documented.

**Acoustic voice features.** Voice pitch (F0) and related features support prosody and speaker research; the YIN algorithm and its probabilistic successors are the standard estimators [[20]](#ref-20), implemented accessibly in librosa [[21]](#ref-21), with toolkits like openSMILE providing larger feature inventories [[22]](#ref-22). This literature also warns clearly against reading acoustic categories as identities [[8]](#ref-8).

**Topic modelling.** LDA is the canonical probabilistic topic model, representing documents as mixtures of word-distribution topics [[23]](#ref-23); SPoRC used it at scale [[1]](#ref-1). Embedding-based models replace word counts with learned meaning representations: BERT [[24]](#ref-24) and Sentence-BERT [[4]](#ref-4) provide the embeddings, and BERTopic assembles them with UMAP [[5]](#ref-5), HDBSCAN [[6]](#ref-6), and c-TF-IDF into a complete topic model [[7]](#ref-7). Coherence measures give quantitative support for judging topics [[29]](#ref-29).

**The gap.** All building blocks exist, and SPoRC shows the large-scale English case. Missing is a transparent, reproducible route for a smaller German-language domain corpus on modest hardware, with speaker attribution and acoustic categories handled cautiously — which is what this project contributes.

# 3. Research Design and Dataset

## 3.1 Research design

The project follows a design-science and exploratory logic with two inseparable outputs: a working pipeline artefact, and an empirical analysis of the topics in the corpus it produces. The sequence is fixed: assemble a seed list, download episodes, transcribe and diarize, build chunk documents, train and compare BERTopic configurations on identical inputs, and interpret the results with attention to coverage, outliers, coherence, and domain plausibility.

## 3.2 Corpus source

The seed source is the podcast list [`data_sources/list.xlsx`](data_sources/list.xlsx). The downloader queries the fyyd podcast directory through its public Application Programming Interface (API) [[9]](#ref-9). fyyd is a metadata source, not an audio host: it indexes feeds, while the audio stays on the publishers' servers and is reached through enclosure links. Metadata is stable, audio availability is not — which motivates downloading eagerly rather than streaming on demand. The supporting RSS and Podigee routes ([`rss_download.py`](acquisition/rss_download.py), [`podigee_scrape.py`](acquisition/podigee_scrape.py)) remain recovery tools; changing the discovery source would change the episode population, so they are not silently interchangeable with the documented fyyd workflow.

## 3.3 Corpus size and attrition

<a id="table-1"></a>

| Quantity                                        |   Value |
| ----------------------------------------------- | ------: |
| Podcasts registered in the manifest             |      84 |
| Episodes registered in the manifest             |   4,530 |
| Episodes successfully transcribed               |   4,416 |
| Episodes failed at the transcription stage      |     114 |
| Episodes successfully chunked                   |   4,400 |
| Completed episodes without a retained chunk     |      16 |
| Chunks in the final BERTopic input              | 191,183 |
| Podcast folders represented in the chunk corpus |      83 |

_Table 1. Corpus coverage and attrition across the pipeline stages._

The attrition is small — and, more importantly, documented: the manifest and the chunk-building state files distinguish missing data, failed processing, and completed work, so the corpus size hides no silent failures. One podcast contributed no successfully chunked episode, which is why 83 podcast folders remain in the chunk corpus.

## 3.4 Units of analysis

The corpus changes grain several times. Treating those levels as interchangeable would obscure both the meaning of a row and the uncertainty introduced at each transformation.

<a id="table-2"></a>

| Level                | One row represents                                   | Principal identifier           | Typical use                             |
| -------------------- | ---------------------------------------------------- | ------------------------------ | --------------------------------------- |
| Manifest             | one discovered audio episode                         | `episode_id`                   | inventory, state, retries, paths        |
| Episode Parquet      | one successfully processed episode                   | `episode_id`                   | complete transcript and episode summary |
| Segment Parquet      | one Whisper timing segment with one selected speaker | `episode_id` + `segment_idx`   | time-aligned transcript analysis        |
| Chunk Parquet        | several consecutive segment rows                     | `chunk_id`                     | embeddings, retrieval, topic modelling  |
| Document-topic table | one chunk in one model run                           | `chunk_id`; run-local `doc_id` | topic assignment and comparison         |
| Topic table          | one discovered cluster or outlier class              | `topic`                        | interpretation and reporting            |

_Table 2. Data levels and their intended use._

The chunk is the central unit for topic modelling; [Section 4.10](#410-why-the-modelling-unit-is-a-chunk) explains why.

## 3.5 Data storage and files in this checkout

All processed outputs are stored in Parquet, a column-oriented table format: compact, typed, fast to read, and directly usable from Python. Selected tables are mirrored as Comma-Separated Values (CSV) files for quick inspection. Three artefact families exist per episode: an episode table, a segment table, and a debug JSON (JavaScript Object Notation) file preserving the raw model outputs.

If a generated file is absent from this checkout, restore it to the expected relative path below or recreate it from the previous stage.

<a id="table-3"></a>

| Output                | Expected local path                                                                                        | Present here | How to create it                       |
| --------------------- | ---------------------------------------------------------------------------------------------------------- | -----------: | -------------------------------------- |
| Episode ledger        | [`outputs/state/manifest.parquet`](outputs/state/manifest.parquet)                                         |          yes | scan audio with the Stage 2 runner     |
| Failure history       | [`outputs/state/failures.parquet`](outputs/state/failures.parquet)                                         |          yes | appended during Stage 2 attempts       |
| Speaker/F0 audit      | [`outputs/state/audit_missing_speaker_gender.parquet`](outputs/state/audit_missing_speaker_gender.parquet) |          yes | run the audit utility                  |
| Episode Parquet files | [`outputs/parquet/episodes/`](outputs/parquet/episodes/)                                                   |        4,416 | Stage 2 success output                 |
| Segment Parquet files | [`outputs/parquet/segments/`](outputs/parquet/segments/)                                                   |        4,416 | Stage 2 success output                 |
| Raw debug JSON        | `outputs/json_debug/<episode_id>.json`                                                                     |           no | rerun Stage 2 for the required episode |
| Stage 3 chunk table   | `outputs/chunk_build/chunks_input.parquet`                                                                 |           no | run the Stage 3 command                |
| Embedding matrices    | `outputs/common_chunks/embedding_cache/`                                                                   |           no | compute from the shared chunk file     |
| BERTopic runs         | `outputs/<run>/podcast_chunks_sw-de/`                                                                      |           no | train or restore the selected run      |

_Table 3. Files available in the current checkout._

New runtime files under `outputs/` are excluded by [`.gitignore`](.gitignore). The Stage 2 snapshot remains tracked because ignore rules do not remove files that are already versioned.

## 3.6 Functional and research requirements

<a id="table-4"></a>

| Category               | Requirement                                                             | Implementation                                                                                                                |
| ---------------------- | ----------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Acquisition            | resolve the selected podcast list and download its episodes             | [`fyyd_download.py`](acquisition/fyyd_download.py) with [`list.xlsx`](data_sources/list.xlsx)                                 |
| Batch operation        | process large episode collections incrementally                         | [`StateStore`](pipeline/batch_podcast_runner.py#L150) and manifest status                                                     |
| Failure recovery       | preserve errors without losing successful work                          | append-only [`failures.parquet`](outputs/state/failures.parquet) and retry flags                                              |
| Source tracking        | retain source show, episode, speaker, and time                          | repeated keys and source fields in each Parquet level                                                                         |
| Standard formats       | support efficient columnar analysis                                     | Parquet as the primary data format; CSV for selected inspection copies                                                        |
| Reproducibility        | keep identifiers stable while the source and chunk rules stay unchanged | [`stable_episode_id()`](pipeline/pipeline_core.py#L35) and [`stable_chunk_id()`](pipeline/run_bertopic_from_manifest.py#L244) |
| Controlled experiments | compare model settings over identical vectors                           | the same chunk file and reused embedding matrix                                                                               |
| Auditability           | expose missing or uncertain speaker/F0 results                          | [`audit_missing_speaker_gender.py`](tools/audit_missing_speaker_gender.py)                                                    |
| Portability            | execute from local or mounted storage                                   | Command-Line Interface (CLI) paths; machine-local manifest rebasing                                                           |

_Table 4. Functional and research requirements and their implementation._

## 3.7 Ethical starting point

Podcast episodes are publicly distributed, but public availability does not remove ethical obligations: transcription makes audio searchable, speaker attribution amplifies recognition errors, and pitch-based categories become harmful the moment they are read as identities. The project therefore redistributes no audio, keeps speakers anonymous, analyses in aggregate, and limits all claims about individuals. The full framework is in [Chapter 8](#8-discussion-limitations-and-ethics).

# 4. Theoretical Foundation

This chapter explains the models the pipeline is built from, in the order the data meets them — and why each one was chosen.

## 4.1 Automatic speech recognition with Whisper

ASR estimates _what was said and when_. OpenAI Whisper was trained on roughly 680,000 hours of multilingual audio [[2]](#ref-2) and outputs _segments_: start time, end time, and the recognised text. Segment boundaries follow acoustics, not grammar — a segment is typically 1–30 seconds and may end mid-sentence. Whisper was chosen because it handles many languages (the corpus is mostly German), produces the timestamps the speaker alignment needs, and runs locally, so audio never leaves the research machine. It is not error-free: it can invent text during music or silence ("hallucinations") and degrade on poor audio [[18]](#ref-18), so its output is treated as model output, never as a source transcript.

## 4.2 Speaker diarization with pyannote

Diarization estimates _when different voices are active_. The pipeline uses `pyannote/speaker-diarization-3.1` [[3]](#ref-3) [[19]](#ref-19) because it is open, locally runnable, and benchmarked. Its labels (`SPEAKER_00`, …) are anonymous and episode-local; the pipeline deliberately does not link voices across episodes or infer names — that would add error sources and privacy risks. Diarization errors propagate: fragmented voices, overlap misattribution, and phantom speakers from jingles are all possible and are kept inspectable.

## 4.3 Aligning transcripts and speakers

Whisper and pyannote segment time independently, so their boundaries never match exactly. Each Whisper segment is assigned to the speaker interval sharing the most time with it (maximum overlap); with no overlap at all, the label is `Unknown`. The rule is transparent and auditable, which is why it was preferred over splitting or voting schemes. It also cleanly separates three error types: a transcription error affects the text, a diarization error affects the attribution, and an alignment error connects otherwise valid outputs incorrectly.

## 4.4 Voice pitch and perceived vocal gender

The fundamental frequency (F0) of a voice is its physical pitch in Hertz. Per diarized speaker, up to 90 seconds of speech are analysed with `librosa.pyin` [[21]](#ref-21), a probabilistic refinement of the YIN algorithm [[20]](#ref-20). Stored are the median F0, the voiced ratio (share of frames with measurable pitch), the IQR, and a simplified category: below 155 Hz `male`, above 185 Hz `female`, between them `borderline`, and `unknown` when too little voiced material exists. The wording _perceived vocal gender_ is deliberate: these categories describe pitch in a limited sample, never a person's identity [[8]](#ref-8). The category set is not forced into a binary, and the continuous measurements stay in every table so the simplification never has to be trusted.

## 4.5 Embeddings and the sentence-transformer model

An _embedding_ is a list of numbers representing a text's meaning; similar meanings land near each other, even without shared words. That property is what lets two speakers discuss the same theme in different vocabulary and still be grouped together. The technique comes from transformer encoders (BERT [[24]](#ref-24)) adapted for whole-passage embeddings by Sentence-BERT (SBERT) [[4]](#ref-4). The model used here is [`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) — a compact multilingual MiniLM [[25]](#ref-25) producing 384-dimensional vectors. It was chosen because it covers German well, is light enough to embed 191,183 documents repeatedly on a mid-range GPU, and — as [Chapter 7](#7-results-and-evaluation) shows — larger encoders bought no advantage on this corpus. This is not Retrieval-Augmented Generation (RAG) [[30]](#ref-30): RAG retrieves passages for a generative model; BERTopic only groups a corpus and generates nothing.

## 4.6 Dimensionality reduction with UMAP

UMAP [[5]](#ref-5) compresses the 384-dimensional embeddings to five dimensions while preserving neighbourhood structure, because density-based clustering works poorly in very high dimensions. Its key setting is `n_neighbors`: small values emphasise fine local structure, large values broader structure. The experiments compare 30, 50, and 100, with `n_components=5`, `min_dist=0.0`, cosine distance, and a fixed seed of 42 for repeatability.

## 4.7 Density-based clustering with HDBSCAN

HDBSCAN [[6]](#ref-6) finds dense groups of points and refuses to assign points in low-density areas: they receive topic `−1` and are called outliers. That refusal is a feature for conversational transcripts, which genuinely contain non-thematic material (greetings, transitions, advertisements). `min_cluster_size` sets the minimum evidence for a topic (30/50/80 compared); `min_samples` sets how conservative the density estimate is (raising it from 1 to 5 pushed many more documents into the outlier class, so the selected configuration keeps 1).

## 4.8 Topic descriptions with c-TF-IDF

Clusters are numbered, not explained. BERTopic describes each one with class-based TF-IDF [[7]](#ref-7): concatenate a topic's documents, count words and phrases, and down-weight terms that appear in many topics. What remains are the words that make a topic _different_ — not merely frequent. Stopwords (extremely common words) are removed first; person names can optionally be removed too, which is a research decision, since a host's name is noise but a public figure's name may be the subject of discussion.

## 4.9 BERTopic: the assembled model

<a id="figure-1"></a>

```mermaid
flowchart LR
    A[chunk_text] --> B[SentenceTransformer vector]
    B --> C[UMAP neighbourhood]
    C --> D[HDBSCAN cluster or -1]
    D --> E[CountVectorizer terms]
    E --> F[c-TF-IDF scores]
    F --> G[Automatic topic representation]
```

_Figure 1. The topic description is produced after semantic clustering; it is not the embedding itself._

Each component answers its own question — position in meaning-space, workable geometry, dense group or outlier, distinguishing words — and none produces a final human label by itself. BERTopic was preferred over LDA [[23]](#ref-23) because embeddings handle the synonyms and fragments of conversation better than word counts, and because the explicit outlier class is honest for a corpus with much non-thematic talk. No LDA baseline was trained; that is a scope decision, not a benchmark result. BERTopic's optional _topic reduction_ merges similar topics to a target count (150/200 in the experiments) — convenient, but researcher-chosen, so the unreduced model is kept as well.

## 4.10 Why the modelling unit is a chunk

A Whisper segment is too small — often half a sentence whose meaning depends on its neighbours. A whole episode is too large — one vector would average introductions, advertisements, several speakers, and multiple themes. The chunk is the constructed middle level: consecutive segments from one episode, one speaker where possible, roughly 220 and at most 320 words. Very small chunks give weak vectors and high outlier rates; very large chunks blur topics; a few hundred words give a stable vector and a focused document. Chunking therefore defines the population every embedding and cluster is based on — it is a hyperparameter of the analysis, not a formatting step — and each chunk keeps its episode, speaker, pitch category, and time span attached.

# 5. Pipeline Architecture and Design

## 5.1 Design goals and constraints

The pipeline ran on a single workstation with an NVIDIA Quadro P5000 GPU and no root access on the server. Five goals follow from processing thousands of long audio files under those constraints: reproducibility (explicit configuration, deterministic identifiers), resumability (a ledger saved after every episode), fault tolerance (failure logging and retries), auditability (intermediate outputs kept), and modularity (five separable concerns).

## 5.2 System architecture

<a id="figure-2"></a>

```mermaid
flowchart LR
    A[Selected podcasts in list.xlsx] --> B[fyyd search and episode lookup]
    B --> C[Audio acquisition]
    C --> D[Local episode audio]
    D --> E[Whisper ASR]
    D --> F[pyannote diarization]
    E --> G[Temporal speaker alignment]
    F --> G
    D --> H[F0 extraction]
    F --> H
    G --> I[Episode and segment Parquet]
    H --> I
    I --> J[Speaker-aware chunk construction]
    J --> K[SentenceTransformer embeddings]
    K --> L[UMAP reduction]
    L --> M[HDBSCAN clustering]
    M --> N[c-TF-IDF representation]
    N --> O[Document topics and topic inventory]
```

_Figure 2. End-to-end architecture. Each arrow represents a persisted or explicit in-memory transformation; object storage is not a processing component._

## 5.3 Manifest-driven processing

Every audio file receives a deterministic identifier from its resolved absolute path:

<a id="listing-1"></a>

```python
def stable_episode_id(path: Path) -> str:
    return hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()
```

_Listing 1. [`stable_episode_id()`](pipeline/pipeline_core.py#L35) creates the episode key used in every later table._

Scanning the same file at the same path produces the same ID; moving the file produces another ID even with unchanged bytes ([Section 6.4](#64-stage-3-chunk-construction) covers the consequence). A manifest row starts `pending`, becomes `running`, and ends `done` or `failed`; the manifest is saved before processing starts and after every episode, so an interruption costs at most one episode. Failed attempts are also appended to a failure log that later successful retries do not erase.

## 5.4 Episode artefacts

Each completed episode yields three artefacts: an episode Parquet row (metadata, language, full transcript, counts), a segment Parquet table (every matched segment with timing, speaker, pitch, text), and a debug JSON preserving the raw model outputs. The bundle clarifies the contract between per-episode processor and batch runner and allows auditing without re-running the models.

## 5.5 Resumability and recovery

`--rebuild_manifest` rescans the download tree and merges with the existing ledger; `--skip_existing_outputs` marks episodes done when their outputs already exist; `--retry_failed` selects failed rows again; rows left `running` are treated as interrupted work and reprocessed. Multi-day runs meet timeouts, memory fragmentation, corrupt files, and flaky storage — per-episode state turns each from a catastrophic failure into a local one.

## 5.6 From prototype to pipeline

The project began as one monolithic script (kept in the thesis appendix) that transcribed and diarized a single file and printed matched segments. It proved feasibility but had no manifest, no retries, no schemas, no durable outputs. The final architecture keeps its useful logic — the model calls and overlap matching — inside the batchable, stateful design described above.

## 5.7 Separation of concerns

Acquisition, per-episode processing, state persistence, chunk construction, and topic modelling are separate. Each stage can be rerun and audited independently, and each component can be replaced — a faster ASR model, an upgraded pyannote, recalibrated pitch thresholds, different chunk rules, another clustering method — without re-downloading a single episode.

# 6. Implementation and Realisation

## 6.1 Environments and hardware

Stages 1–2 run in Environment A, Stages 3–4 in Environment B (different recorded PyTorch families; see [Installation](#installation)). All recorded processing used a Quadro P5000. Two hardware-specific decisions: Whisper runs with `fp16=False` (no reliable half-precision benefit on this GPU; stability preferred), and audio decoding is routed through librosa because torch-based decoders need shared FFmpeg libraries that cannot be installed without root. GPU acceleration changes feasibility, not method: a CPU smoke test validates paths and schemas, but full-corpus runtimes grow substantially. Whisper selects CUDA (NVIDIA's GPU computing platform) automatically when available; pyannote moves to the GPU only with `--diar_gpu`; the embedding device accepts `auto`, `cpu`, or `cuda`.

## 6.2 Stage 1: podcast acquisition

### Input and method

The acquisition corpus is defined by [`list.xlsx`](data_sources/list.xlsx). For each row, [`fyyd_download.py`](acquisition/fyyd_download.py#L101) reads `Podcast Name`, with `name` as a fallback, and queries the fyyd API. [`fyyd_search_podcast()`](acquisition/fyyd_download.py#L29) selects the first returned podcast. [`fyyd_get_episodes()`](acquisition/fyyd_download.py#L43) then requests up to 1,000 episodes for the selected fyyd identifier.

Each episode supplies a title, fyyd episode identifier, episode number, and enclosure URL. [`download_audio()`](acquisition/fyyd_download.py#L53) streams the enclosure in 256 KiB blocks to `fyyd_downloads/<podcast name>/`, so an episode never has to fit into memory. [`download_with_retries()`](acquisition/fyyd_download.py#L78) makes at most three attempts, and the outer loop waits three seconds between episodes to avoid sending requests continuously.

```bash
source .venv/bin/activate
python acquisition/fyyd_download.py
```

The script has no command-line parameters: its input, download root, and report path are defined at the top of the file. Because the first fyyd search result is accepted automatically, podcast names in [`list.xlsx`](data_sources/list.xlsx) should be checked for ambiguity before a large run.

### Output and validation

```text
fyyd_downloads/
├── Podcast A/
│   ├── First episode-12.mp3
│   └── Second episode-13.mp3
└── Podcast B/
    └── Interview-41.mp3
```

The downloader records one result object per spreadsheet row in `artifacts/acquisition/fyyd_results.json`: the selected fyyd podcast ID, discovered episode count, successful downloads, failed episode IDs, and any error message. This report connects the selected podcast list to the downloaded audio directories — and makes the "first search result" simplification checkable.

Two limitations require care. The filename expression in [`fyyd_download.py`](acquisition/fyyd_download.py#L136) combines the episode title and number and applies only `os.path.basename` — no full cross-platform normalization. And downloads are written directly to their final `.mp3` path, so an interrupted run can leave a partial file. Check size and decodability before Stage 2.

### Supporting acquisition files

[`rss_download.py`](acquisition/rss_download.py) (driven by [`redownload_list.xlsx`](data_sources/redownload_list.xlsx)) and [`podigee_scrape.py`](acquisition/podigee_scrape.py) (writing [`podigee_episodes.csv`](data_sources/podigee_episodes.csv)) are retained recovery utilities, not acquisition entry points for the documented corpus.

## 6.3 Stage 2: transcription, diarization, and gender analysis

### Command and exact output paths

[`batch_podcast_runner.py`](pipeline/batch_podcast_runner.py) scans downloaded audio, keeps the processing status, and writes the output files. [`pipeline_core.py`](pipeline/pipeline_core.py) transcribes and analyses one episode. The following smoke test processes at most one episode and keeps its files separate from the included corpus snapshot:

```bash
source .venv/bin/activate
export PYANNOTE_TOKEN="hf_replace_with_your_read_token"

python pipeline/batch_podcast_runner.py \
  --downloads fyyd_downloads \
  --out_root outputs/smoke_test \
  --state_dir outputs/smoke_test/state \
  --whisper_model small \
  --limit 1 \
  --gender \
  --rebuild_manifest
```

For this exact command, the files are written here:

```text
outputs/smoke_test/
├── state/
│   ├── manifest.parquet
│   └── failures.parquet                 # created after the first failure
├── parquet/
│   ├── episodes/<episode_id>.parquet    # one row per completed episode
│   └── segments/<episode_id>.parquet    # many timestamped rows per episode
└── json_debug/<episode_id>.json         # model outputs before table conversion
```

`--out_root` controls the episode, segment, and debug locations. `--state_dir` independently controls the manifest and failure locations. The included full-corpus snapshot instead uses [`outputs/state/`](outputs/state/) and [`outputs/parquet/`](outputs/parquet/); raw debug JSON files are not included in this checkout. Supported audio extensions are `.mp3`, `.wav`, `.m4a`, `.flac`, `.ogg`, and `.aac`.

### Episode identity and processing status

[`build_episode_inventory()`](pipeline/pipeline_core.py#L53) records every audio file and creates its `episode_id` with [Listing 1](#listing-1). [`StateStore`](pipeline/batch_podcast_runner.py#L150) writes `manifest.parquet` before processing starts and after every result. `--retry_failed` includes failed rows in a later run; each failed attempt is also appended to `failures.parquet`, and a successful retry does not erase that history.

<a id="table-5"></a>

| Manifest column           | Stored value                                          |
| ------------------------- | ----------------------------------------------------- |
| `episode_id`              | SHA-1 key calculated from the resolved audio path     |
| `podcast_folder`          | name of the podcast directory below `--downloads`     |
| `podcast_dir`             | resolved directory path for that podcast              |
| `episode_path`            | resolved source-audio path                            |
| `episode_name`            | audio filename without its extension                  |
| `audio_ext`               | lower-case audio extension                            |
| `file_size_bytes`         | source file size at the last inventory scan           |
| `mtime_ns`                | source file modification time in nanoseconds          |
| `status`                  | `pending`, `running`, `done`, or `failed`             |
| `attempt_count`           | number of processing attempts                         |
| `last_error`              | latest exception text, otherwise empty                |
| `last_run_started_at`     | UTC start time of the latest attempt                  |
| `last_run_finished_at`    | UTC completion or failure time                        |
| `runtime_sec`             | successful processing duration                        |
| `output_episode_parquet`  | exact path of the episode table written after success |
| `output_segments_parquet` | exact path of the segment table written after success |
| `output_debug_json`       | exact path of the debug JSON written after success    |

_Table 5. Columns written to `manifest.parquet` by [`StateStore.save_manifest()`](pipeline/batch_podcast_runner.py#L166)._

`failures.parquet` contains `episode_id`, `episode_path`, `podcast_folder`, `attempt_count`, `error`, and `logged_at`. Each row represents one failed attempt rather than one unique episode.

### Transcription and speaker alignment

<a id="figure-3"></a>

```mermaid
sequenceDiagram
    participant R as Batch runner
    participant W as Whisper
    participant D as pyannote
    participant A as Alignment
    participant P as File writer
    R->>W: episode audio
    W-->>R: text, timestamps, detected language
    R->>D: mono 16 kHz waveform
    D-->>R: anonymous speaker intervals
    R->>A: both interval sequences
    A-->>R: one selected speaker per Whisper segment
    R->>P: manifest, episode row, segment rows, debug JSON
```

_Figure 3. Whisper and pyannote run separately; their time intervals are combined afterwards._

[`PodcastPipeline.transcribe()`](pipeline/pipeline_core.py#L245) returns the Whisper segments and detected language. [`PodcastPipeline.diarize()`](pipeline/pipeline_core.py#L250) produces anonymous speaker intervals from the shared 16 kHz mono waveform; the loader tolerates several pyannote API variants and falls back to the CPU with a warning if the GPU transfer fails. [`match_segments()`](pipeline/pipeline_core.py#L101) assigns each Whisper segment to the speaker interval with the greatest overlap:

<a id="listing-2"></a>

```python
overlap_start = max(t_start, float(d["start"]))
overlap_end = min(t_end, float(d["end"]))
overlap = max(0.0, overlap_end - overlap_start)

if overlap > best_overlap:
    best_overlap = overlap
    best_speaker = d["speaker"]
```

_Listing 2. Maximum-overlap assignment in [`match_segments()`](pipeline/pipeline_core.py#L101)._

The rule selects one speaker even when voices overlap or a Whisper segment crosses a speaker change. If no speaker interval overlaps the transcript interval, the stored label is `Unknown`.

### Pitch analysis

With `--gender`, [`concat_turns()`](pipeline/pipeline_core.py#L129) concatenates up to 90 seconds of qualifying speech per diarized speaker, and [`estimate_gender_from_f0()`](pipeline/pipeline_core.py#L160) runs `librosa.pyin` (range 50–400 Hz, frame 2048, hop 256 at 16 kHz) to calculate median F0, voiced ratio, and F0 IQR.

<a id="table-6"></a>

| Parameter       | Default | Purpose                               |
| --------------- | ------: | ------------------------------------- |
| `min_turn_sec`  |   1.0 s | drop turns too short for stable pitch |
| `max_total_sec` |  90.0 s | bound runtime and speaker dominance   |
| Sample rate     |  16 kHz | standardise audio for analysis        |
| Channels        |    mono | remove stereo variation               |

_Table 6. Speaker-audio aggregation parameters for pitch analysis._

<a id="table-7"></a>

|                    Median F0 | Stored pitch-based category |
| ---------------------------: | --------------------------- |
|                 below 155 Hz | `male`                      |
|                   155–185 Hz | `borderline`                |
|                 above 185 Hz | `female`                    |
| insufficient voiced material | `unknown`                   |

_Table 7. Pitch-based categories (voiced ratio below 0.25 always yields `unknown`)._

The stored `gender_confidence` is a bounded heuristic, not a calibrated probability: it grows with distance below 155 Hz (scaled by 50 Hz) or above 185 Hz (scaled by 60 Hz) and peaks near 170 Hz inside the borderline zone. These categories describe pitch in the selected audio sample — they are not verified or self-reported gender, and the continuous measurements remain in the segment table so the categories never have to be treated as facts.

### Episode, segment, and debug contents

[`write_artifacts()`](pipeline/batch_podcast_runner.py#L240) writes the episode Parquet, segment Parquet, and debug JSON only after [`PodcastPipeline.process_episode()`](pipeline/pipeline_core.py#L291) completes successfully.

<a id="table-8"></a>

| Episode column        | Stored value                                       |
| --------------------- | -------------------------------------------------- |
| `episode_id`          | episode key used by the manifest and segment table |
| `podcast_folder`      | source podcast directory name                      |
| `episode_path`        | resolved source-audio path                         |
| `episode_name`        | audio filename without its extension               |
| `whisper_language`    | language code predicted by Whisper                 |
| `whisper_text_full`   | all Whisper segment text joined in time order      |
| `runtime_sec`         | processing duration                                |
| `n_whisper_segments`  | number of original Whisper segments                |
| `n_diarized_segments` | number of pyannote speaker intervals               |
| `n_segments`          | number of aligned transcript rows                  |
| `n_speakers`          | number of anonymous pyannote labels                |
| `speakers_json`       | JSON list of anonymous speaker labels              |
| `speaker_gender_json` | JSON object containing the per-speaker F0 results  |

_Table 8. One-row episode Parquet schema._

<a id="table-9"></a>

| Segment column      | Stored value                                                        |
| ------------------- | ------------------------------------------------------------------- |
| `episode_id`        | source episode key                                                  |
| `podcast_folder`    | source podcast directory name                                       |
| `episode_path`      | resolved source-audio path                                          |
| `episode_name`      | audio filename without its extension                                |
| `whisper_language`  | language code predicted for the episode                             |
| `segment_idx`       | zero-based Whisper segment position                                 |
| `start`             | segment start time in seconds                                       |
| `end`               | segment end time in seconds                                         |
| `speaker`           | speaker interval selected by maximum overlap                        |
| `gender`            | pitch-based category for the selected speaker                       |
| `gender_confidence` | rule-based score calculated from the median F0 and configured bands |
| `f0_median_hz`      | median voiced F0 for the selected speaker                           |
| `voiced_ratio`      | share of analysed frames with an F0 value                           |
| `f0_iqr_hz`         | interquartile range of voiced F0 values                             |
| `text`              | Whisper text for this time interval                                 |

_Table 9. Many-row segment Parquet schema; this table is the direct text input to Stage 3._

The debug JSON retains the top-level keys `episode_id`, `podcast_folder`, `episode_path`, `whisper_language`, `whisper_segments`, `whisper_text_full`, `diarized_segments`, `segments`, `speaker_gender`, and `runtime_sec` — the model outputs used to build the two Parquet tables.

### A worked example

The stored [`0746…episode.parquet`](outputs/parquet/episodes/0746f4b7a1cc7eb5b2f7e07e3e792b20b75c4753.parquet) describes `#Träume-16`: Whisper detected German; the file records 277 Whisper segments, 298 speaker intervals, five speakers, and a runtime of 111.6 seconds. Its corresponding [`0746…segments.parquet`](outputs/parquet/segments/0746f4b7a1cc7eb5b2f7e07e3e792b20b75c4753.parquet) begins as follows:

| Index |      Time | Speaker      | F0 category | Transcript excerpt                                                     |
| ----: | --------: | ------------ | ----------- | ---------------------------------------------------------------------- |
|     0 |  0.0–14.0 | `SPEAKER_04` | `female`    | `Hallo und herzlich willkommen ... Die 16. Episode zum Thema Träumen.` |
|     1 | 14.0–22.5 | `SPEAKER_04` | `female`    | `Zum Thema Träumen ... wir haben lange nach dem Lied gesucht ...`      |
|     3 | 24.5–31.0 | `SPEAKER_04` | `female`    | `Deswegen singe ich ein ganz bekanntes Lied, Traum von Amsterdam.`     |
|     4 | 31.0–45.0 | `SPEAKER_01` | `female`    | `Traum von Amsterdam ...`                                              |

Inspect both files directly with:

```bash
python - <<'PY'
import pandas as pd

episode_id = "0746f4b7a1cc7eb5b2f7e07e3e792b20b75c4753"
episode = pd.read_parquet(f"outputs/parquet/episodes/{episode_id}.parquet")
segments = pd.read_parquet(f"outputs/parquet/segments/{episode_id}.parquet")

print(episode.T)
print(segments[["start", "end", "speaker", "gender", "text"]].head(10))
PY
```

### Failure modes and the speaker audit

The recorded failure log holds 343 failed attempts across 115 distinct episodes — and 342 of the 343 carry the same error class, an FFmpeg `Failed to load audio` error. Attrition is therefore driven almost entirely by unreadable source files (corrupted or partial downloads), not by model behaviour. The final manifest marks 114 episodes as failed.

Failure can also be partial: an episode can transcribe while diarization returns nothing. [`audit_missing_speaker_gender.py`](tools/audit_missing_speaker_gender.py#L40) records issue codes instead of discarding episodes. The stored audit table has 229 rows: the 114 failed episodes plus 115 completed episodes with speaker/F0 issues — mostly an empty diarization result with all-`unknown` pitch categories (108), empty segment tables (4), and pitch-only issues (3). Transcript-only episodes remain available for analyses that do not require speakers.

```bash
source .venv/bin/activate
python tools/audit_missing_speaker_gender.py \
  --manifest outputs/state/manifest.parquet
```

## 6.4 Stage 3: chunk construction

### Input preparation and selection rules

Stage 3 reads [`outputs/state/manifest.parquet`](outputs/state/manifest.parquet), the episode Parquet files, and the segment Parquet files produced by Stage 2.

**Why a local manifest copy is needed:** Stage 2 wrote the manifest on the original processing machine, so its two output-path columns contain that machine's absolute paths (for example `/home/…/outputs/parquet/episodes/<episode_id>.parquet`). On any other machine those paths do not exist — the same files live in this checkout under [`outputs/parquet/`](outputs/parquet/). Stage 3 opens exactly the paths stored in the manifest, so without this step it would find no files at all. Listing 3 therefore copies the manifest and rewrites only the two path columns so they point into the current checkout. Two things deliberately do not change: the recorded manifest itself stays untouched, because it is part of the documented corpus; and every `episode_id` stays identical, because the IDs are stored values hashed from the original *audio* paths ([Listing 1](#listing-1)) — rewriting the *output* paths does not affect them, so all later joins keep working.

The step is only necessary because the corpus changed machines. If Stage 2 and Stage 3 run on the **same machine** and the `outputs/` tree has not moved, the stored paths are still valid — skip this step and pass `outputs/state/manifest.parquet` to `--manifest` directly.

Create the local copy before running chunk construction:

<a id="listing-3"></a>

```bash
source .venv_bertopic/bin/activate

python - <<'PY'
from pathlib import Path
import pandas as pd

output_root = Path("outputs").resolve()
source = output_root / "state" / "manifest.parquet"
destination = output_root / "state" / "manifest.local.parquet"

manifest = pd.read_parquet(source)
manifest["output_episode_parquet"] = manifest["episode_id"].map(
    lambda episode_id: str(output_root / "parquet" / "episodes" / f"{episode_id}.parquet")
)
manifest["output_segments_parquet"] = manifest["episode_id"].map(
    lambda episode_id: str(output_root / "parquet" / "segments" / f"{episode_id}.parquet")
)
manifest.to_parquet(destination, index=False)
print(destination)
PY
```

_Listing 3. Create `outputs/state/manifest.local.parquet` without changing episode IDs or the recorded manifest._

[`load_manifest()`](pipeline/run_bertopic_from_manifest.py#L263) applies four rules before any segment file is opened: require `episode_id` and both output paths; keep `status=done` (the default `--status` value); remove rows with empty output paths; and keep only the last row of any duplicated `episode_id`. For each retained row, [`join_episode_and_segments()`](pipeline/run_bertopic_from_manifest.py#L366) opens the exact files named in the manifest, joins missing episode fields by `episode_id`, and inserts `unknown` where speaker or gender information is absent — keeping the gap explicit.

### Chunk-construction command

```bash
source .venv_bertopic/bin/activate

python pipeline/run_bertopic_from_manifest.py \
  --manifest outputs/state/manifest.local.parquet \
  --output-dir outputs/chunk_build \
  --no-train
```

Because `--no-train` is present, this runs manifest selection and chunk construction only: no embedding model is loaded and no BERTopic model is fitted. Omitting `--chunk-episode-limit` processes every episode not already marked `done` in the chunk-build state; add `--chunk-episode-limit 600` to bound one invocation.

### Files written by the command

```text
outputs/chunk_build/
├── chunks_input.parquet
├── chunks_input.csv
├── chunk_build_state.parquet
└── chunk_build_failures.parquet    # created after the first failed episode
```

<a id="table-10"></a>

| Output path                                        | Contents                                                            |
| -------------------------------------------------- | ------------------------------------------------------------------- |
| `outputs/chunk_build/chunks_input.parquet`         | all accumulated chunk rows; direct input to embeddings and BERTopic |
| `outputs/chunk_build/chunks_input.csv`             | the same rows in a larger, human-inspectable format                 |
| `outputs/chunk_build/chunk_build_state.parquet`    | latest chunking status for each episode                             |
| `outputs/chunk_build/chunk_build_failures.parquet` | one row for every failed chunking attempt                           |

_Table 10. Files written by the Stage 3 command above. These files are generated locally and are not present in this checkout._

The state table contains `episode_id`, `status`, `n_chunks`, `n_segments`, `error`, `processed_at`, `runtime_sec`, and the two source paths. The failure table contains `episode_id`, `error`, `logged_at`, and the two source paths.

### How transcript rows become chunks

<a id="figure-4"></a>

```mermaid
flowchart TD
    A[One completed manifest row] --> B[Open its segment Parquet]
    B --> C[Add missing episode fields]
    C --> D[Sort by episode and timestamp]
    D --> E[Normalize whitespace]
    E --> F[Remove segments shorter than 2 words]
    F --> G[Append the next segment]
    G --> H{Close the current chunk?}
    H -->|speaker changes| I[Build one candidate chunk]
    H -->|current chunk has at least 220 words| I
    H -->|next segment would exceed 320 words| I
    H -->|no| G
    I --> J[Assign chunk_id]
    J --> K[Remove chunks shorter than 20 words]
    K --> L[chunks_input.parquet and .csv]
```

_Figure 4. Stage 3 combines consecutive Stage 2 transcript rows into the documents used by BERTopic._

The steps of Figure 4, one by one:

1. **One completed manifest row.** Each loop iteration handles exactly one episode: a manifest row with `status=done` and valid output paths (selection rules above).
2. **Open its segment Parquet.** [`join_episode_and_segments()`](pipeline/run_bertopic_from_manifest.py#L366) loads the file named in `output_segments_parquet`. A missing, unreadable, or empty file fails this episode; the failure is recorded and the loop continues with the next one.
3. **Add missing episode fields.** Episode-level columns not already present in the segment table are joined on `episode_id` — a left join, because the segment rows are the observations and must never be dropped. Absent `speaker` or `gender` values become `unknown`, keeping the gap explicit instead of silent.
4. **Sort by episode and timestamp.** Rows are ordered by `start`, `end`, and `segment_idx`. Chronological order is part of the meaning of the final document, so it must not depend on the order in which rows happen to be read.
5. **Normalize whitespace.** [`clean_text()`](pipeline/run_bertopic_from_manifest.py#L231) replaces line breaks, carriage returns, and tabs with spaces, collapses runs of spaces into one, and trims both ends — and does nothing else. Example:
   `"  Heute\n sprechen\twir   in der Jugendhilfe. "` becomes `"Heute sprechen wir in der Jugendhilfe."`
   No stemming, no lemmatizing, no translation, no correction: the words stay exactly as Whisper wrote them.
6. **Remove segments shorter than 2 words.** One-word backchannels such as `ja`, `mhm`, or `okay` carry no topical meaning of their own and are dropped (`--min-segment-words`). The documented trade-off: a genuinely meaningful one-word answer is lost as well.
7. **Append the next segment.** A buffer holds the collected rows, their running word count, and the speaker of the first buffered segment; segments are added one at a time, in time order.
8. **Close the current chunk?** Before each addition, the three checks of [Listing 4](#listing-4) run: the speaker changed (keep one voice per document), the buffer already reached 220 words (target met), or adding the segment would pass 320 words (hard cap — the segment itself is never split, so it starts the next chunk instead).
9. **Build one candidate chunk.** [`flush_chunk()`](pipeline/run_bertopic_from_manifest.py#L413) joins the buffered texts with single spaces in time order. The chunk's `start` is the first segment's start, its `end` the last segment's end, and `source_segment_count` records how many rows were merged. A single speaker or gender value is kept; several become `mixed`.
10. **Assign `chunk_id`.** The SHA-1 rule of [Listing 5](#listing-5) fingerprints the episode, the timestamps, the chunk position, and the first 200 characters of text, so every later table can be joined back to this chunk without relying on row order.
11. **Remove chunks shorter than 20 words.** Completed chunks below `--min-doc-words` are dropped, because very short texts produce unstable embeddings. Note this is a different threshold from step 6: one filters *source segments*, the other filters *finished documents*.
12. **`chunks_input.parquet` and `.csv`.** The surviving rows are appended to the accumulated table, duplicates by `chunk_id` are removed, and both formats are saved — Parquet for analysis, CSV for human inspection.

The boundary decision of step 8, as implemented in [`build_chunks_for_episode()`](pipeline/run_bertopic_from_manifest.py#L474):

<a id="listing-4"></a>

```python
if current_rows:
    if speaker_consistent and current_speaker is not None and seg_speaker != current_speaker:
        force_flush = True
    if current_words >= target_words:
        force_flush = True
    if current_words + seg_words > max_words:
        force_flush = True
```

_Listing 4. The three active chunk-closing conditions._

<a id="table-11"></a>

| Parameter              | Default | Exact effect                                                                     |
| ---------------------- | ------: | -------------------------------------------------------------------------------- |
| `--min-segment-words`  |       2 | remove shorter source segments before grouping                                   |
| `--chunk-target-words` |     220 | close the current group before the next segment once 220 words have been reached |
| `--chunk-max-words`    |     320 | close before adding a segment that would exceed 320 words                        |
| `--speaker-consistent` |    true | close before a segment with a different speaker label                            |
| `--min-doc-words`      |      20 | remove completed chunks shorter than 20 words                                    |
| `--chunk-min-words`    |      80 | accepted by the CLI but not used by the current code                             |

_Table 11. Chunk-construction settings used by [`build_chunks_for_episode()`](pipeline/run_bertopic_from_manifest.py#L474)._

The target is not a minimum: a speaker change can close a chunk before it reaches 220 words — which is why the observed median chunk is 97 words ([Section 7.2](#72-the-chunk-corpus)). And because a single source segment is never divided, one unusually long Whisper segment can produce an oversized chunk.

### Chunk identifier, columns, and real example

<a id="listing-5"></a>

```python
payload = f"{episode_id}|{start or 0:.3f}|{end or 0:.3f}|{idx}|{text[:200]}"
chunk_id = hashlib.sha1(payload.encode("utf-8")).hexdigest()
```

_Listing 5. [`stable_chunk_id()`](pipeline/run_bertopic_from_manifest.py#L244) uses the episode, timestamps, chunk position, and first 200 text characters._

The ID stays unchanged only while the source text, ordering, timestamps, and chunk settings remain unchanged.

<a id="table-12"></a>

| Chunk column           | Stored value                                           |
| ---------------------- | ------------------------------------------------------ |
| `chunk_id`             | SHA-1 key for joining chunk and model outputs          |
| `episode_id`           | source episode key                                     |
| `podcast_folder`       | source podcast directory name                          |
| `episode_path`         | source-audio path                                      |
| `speaker`              | one speaker label, or `mixed` if several remain        |
| `gender`               | one pitch-based category, or `mixed` if several remain |
| `start`                | start time of the first source segment                 |
| `end`                  | end time of the last source segment                    |
| `chunk_text`           | joined text passed to SentenceTransformer              |
| `word_count`           | whitespace-separated word count                        |
| `source_segment_count` | number of Stage 2 segment rows combined                |

_Table 12. Columns in `chunks_input.parquet` and `chunks_input.csv`._

Applying these rules to the stored [`0001…segments.parquet`](outputs/parquet/segments/0001dc73f57bfd9a468066244efe6ff720e1cc10.parquet) produces this first retained chunk:

```text
chunk_id:             0b8fc2e3e471ddb1192138841d446a24e4c2a8ae
episode_id:           0001dc73f57bfd9a468066244efe6ff720e1cc10
speaker / F0 category: SPEAKER_00 / female
time:                 30.00–135.04 seconds
word_count:           224
source segments:      19
text:                 "Hello and welcome to a new episode of key moments ..."
```

Nineteen timestamped transcript rows become one BERTopic input document. The episode, speaker, time span, and row count remain available beside the text.

### Resume or rebuild chunk construction

[`build_chunks_resumable()`](pipeline/run_bertopic_from_manifest.py#L534) skips episode IDs whose latest chunk-build status is `done`, saves progress periodically, and removes duplicate `chunk_id` values before saving. Rerun the same Stage 3 command to continue an interrupted build. `--rebuild-chunks` deletes the chunk table and both state files before rebuilding — use it only after intentionally changing the chunk rules, because changed rules define a new document corpus.

## 6.5 Stage 4: embeddings and BERTopic

### Fix the chunk input used by model runs

After Stage 3 completes, make one shared copy that every BERTopic run will read, and record its checksum with the experiment results:

```bash
mkdir -p outputs/common_chunks
cp outputs/chunk_build/chunks_input.parquet \
  outputs/common_chunks/chunks_input.parquet

shasum -a 256 outputs/common_chunks/chunks_input.parquet
```

This command only copies and checks the chunk file; it does not calculate embeddings or start BERTopic.

**Why this step is needed:** Stage 4 exists to compare model settings — different embedding models, UMAP neighbourhoods, cluster sizes. Such a comparison only means something if every run reads *exactly the same documents in exactly the same order*; otherwise a change in topic count or outlier rate could come from the data instead of the settings. The builder's own file cannot guarantee that: Stage 3 is resumable, so `outputs/chunk_build/chunks_input.parquet` grows whenever another increment of episodes is chunked — a model trained against the live file today and another trained tomorrow would silently see two different corpora. The copy in `outputs/common_chunks/` freezes the rows and their order at one known moment, so chunk building can continue without touching the experiment population.

The checksum is the frozen file's identity. Recorded with every run, it later *proves* which runs are comparable ("both read the file with this hash") and exposes any accidental regeneration or overwrite. The embedding cache ([Listing 6](#listing-6)) hashes the same file, so cached vectors can never be silently reused for a corpus they were not computed from. This is also why [Section 7.3](#73-topic-model-comparison) can attribute differences between the eight documented runs to model configuration: all of them read one frozen file.

### Semantic representation

Only `chunk_text` is supplied to SentenceTransformer. The episode, podcast, speaker, and timestamp columns remain beside it for later joins; they do not influence the vector. The default model configured in [`parse_args()`](pipeline/run_bertopic_from_manifest.py#L103) is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` ([Section 4.5](#45-embeddings-and-the-sentence-transformer-model) explains the choice).

Chunk length is counted in whitespace words, whereas the transformer reads subword tokens. The runner does not set `max_seq_length`, so the loaded model's configured limit applies and may truncate a long chunk. Record the effective value before a full experiment:

```bash
python - <<'PY'
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
print(model.max_seq_length)
PY
```

### Embedding reuse

The main runner allows BERTopic [[7]](#ref-7) to calculate embeddings during `fit_transform`. The grid-search runner instead computes the matrix once through [`get_or_compute_embeddings()`](pipeline/greedy_grid_search_bertopic_from_chunks.py#L560) and reuses it for every parameter combination.

<a id="listing-6"></a>

```python
h.update(str(chunks_path.resolve()).encode("utf-8"))
h.update(file_sha1(chunks_path).encode("utf-8"))
h.update(str(args.embedding_model).encode("utf-8"))
h.update(str(args.embedding_revision).encode("utf-8"))
h.update(str(len(chunks)).encode("utf-8"))
h.update(str(chunks[args.id_column].head(20).astype(str).tolist()).encode("utf-8"))
h.update(str(chunks[args.id_column].tail(20).astype(str).tolist()).encode("utf-8"))
```

_Listing 6. Inputs to [`embedding_cache_key()`](pipeline/greedy_grid_search_bertopic_from_chunks.py#L538)._

The `.npy` matrix and JSON metadata are stored under `outputs/common_chunks/embedding_cache/`. The chunk checksum, model, revision, row count, and boundary IDs protect against accidental reuse of a stale or mismatched matrix.

### Model assembly and stopwords

[`build_bertopic()`](pipeline/greedy_grid_search_bertopic_from_chunks.py#L622) combines UMAP, HDBSCAN, CountVectorizer, and c-TF-IDF as described in [Chapter 4](#4-theoretical-foundation). The stopword regime can combine German stopwords, recurring names, manual additions, and [`bertopic_extra_stopwords.txt`](pipeline/bertopic_extra_stopwords.txt); the final set is recorded in each run's `run_config.json`. Person-name removal must be justified by the research question: a host name may be corpus noise, whereas the name of a public figure may be the subject of a discussion.

<a id="table-13"></a>

| Component                  | Setting                                                       |
| -------------------------- | ------------------------------------------------------------- |
| Embedding model            | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Embedding device           | CUDA where available                                          |
| UMAP `n_neighbors`         | 100                                                           |
| UMAP `n_components`        | 5                                                             |
| UMAP `min_dist`            | 0.0                                                           |
| HDBSCAN `min_cluster_size` | 50                                                            |
| HDBSCAN `min_samples`      | 1                                                             |
| Vectorizer n-grams         | 1–3                                                           |
| Vectorizer `min_df`        | 10                                                            |
| Vectorizer `max_df`        | 0.95                                                          |
| Topic reduction            | 200 topics                                                    |

_Table 13. Selected baseline BERTopic configuration ([Section 7.5](#75-the-selected-configuration-and-its-topics))._

The implementation adapts a baseline BERTopic script developed by Samuel Klippert; corpus-specific Parquet parsing, manifest-aware input construction, the chunk builder, and the diagnostics were added for this project.

### Grid search and final run

[`greedy_grid_search_bertopic_from_chunks.py`](pipeline/greedy_grid_search_bertopic_from_chunks.py) first compares UMAP neighbourhood settings at a fixed middle cluster size, then compares cluster sizes at the selected neighbourhood value:

```bash
python pipeline/greedy_grid_search_bertopic_from_chunks.py \
  --chunks-path outputs/common_chunks/chunks_input.parquet \
  --common-chunks-dir outputs/common_chunks \
  --output-dir outputs/bertopic_gridsearch \
  --nn-grid 10,15,20,30,50 \
  --mcs-grid 10,20,30,50,80 \
  --coherence-weight 0.5
```

This loads the frozen chunk file, calculates or reuses its embeddings, fits the requested combinations, evaluates them, and writes a timestamped session below `outputs/bertopic_gridsearch/`. Add `--max-docs 50000` only for a sampled exploratory search. [`composite_scores()`](pipeline/greedy_grid_search_bertopic_from_chunks.py#L728) normalizes coherence and outlier rate, reverses the outlier component so higher coverage scores better, and combines both with the declared weight. Its selected configuration is a comparison aid — `best_config.json` means "best according to the declared scoring rule", not "objectively correct model".

[`rerun_best_bertopic_from_grid.py`](pipeline/rerun_best_bertopic_from_grid.py) converts that result into the main runner's parameters and prints the command unless `--execute` is supplied:

```bash
python pipeline/rerun_best_bertopic_from_grid.py \
  --best-config outputs/bertopic_gridsearch/<session>/best_config.json \
  --manifest outputs/state/manifest.local.parquet \
  --main-script pipeline/run_bertopic_from_manifest.py \
  --output-dir outputs/bertopic_selected
```

### Model outputs

Runs are named so their key parameters are visible (for example `bertopic_minilm_n100_t200`: MiniLM embeddings, 100 UMAP neighbours, reduction to 200 topics) and write their artefacts under `outputs/<run>/podcast_chunks_sw-de/`:

<a id="table-14"></a>

| Output                        | Grain and interpretation                                         |
| ----------------------------- | ---------------------------------------------------------------- |
| `doc_topics.parquet`          | one chunk with its assigned topic; the principal analysis table  |
| `chunks_with_topics.parquet`  | complete chunk row plus `doc_id` and topic                       |
| `topic_info.parquet`          | topic number, size, automatic name, representation, and examples |
| `topic_words.parquet`         | c-TF-IDF terms and scores for each topic                         |
| `representative_docs.parquet` | transcript chunks selected as examples of a topic                |
| `doc_topic_probs.parquet`     | optional probability matrix; potentially large                   |
| `run_config.json`             | parameters, paths, runtime, counts, and completion metadata      |
| `bertopic_model/`             | serialized model files                                           |
| `topics_overview.html`        | interactive intertopic projection                                |
| `topics_barchart.html`        | interactive term-score plots                                     |
| `topics_hierarchy.html`       | hierarchical relationship among topics                           |

_Table 14. Principal outputs under `outputs/<run>/podcast_chunks_sw-de/`._

`doc_id` is local to one fit and may change between runs; `chunk_id` is the correct key for cross-run comparison. Through it, any topic assignment joins back to its chunk, episode, and time span — and ultimately to the original audio.

### Legacy and inactive code paths

`--chunk-min-words` is present in [`run_bertopic_from_manifest.py`](pipeline/run_bertopic_from_manifest.py#L145) but does not affect the current chunk algorithm. [`greedy_grid_search_bertopic.py`](pipeline/greedy_grid_search_bertopic.py) and the standalone CLI in [`bertopic_typisierung.py`](pipeline/bertopic_typisierung.py) originate from another CSV modelling task; they are retained because the active runner imports shared model helpers. The active grid runner is [`greedy_grid_search_bertopic_from_chunks.py`](pipeline/greedy_grid_search_bertopic_from_chunks.py); its tracked [`.bak` copy](pipeline/greedy_grid_search_bertopic_from_chunks.py.bak) differs only in vectorizer defaults and should not be executed.

# 7. Results and Evaluation

The Stage 2 values below were verified from the Parquet files in this checkout. Chunk and BERTopic values are taken from the persisted [`corpus_stats.json`](docs/thesis/corpus_stats.json), because the larger generated files are not locally present.

## 7.1 Corpus snapshot

<a id="table-15"></a>

| Measure                                        | Recorded value |
| ---------------------------------------------- | -------------: |
| Podcasts registered in the manifest            |             84 |
| Episodes registered                            |          4,530 |
| Completed episodes                             |          4,416 |
| Failed episodes                                |            114 |
| Episode and segment Parquet files              |     4,416 each |
| Transcript segments                            |      2,039,935 |
| Mean segments per completed episode            |          461.9 |
| Median detected speakers per completed episode |              2 |
| Episodes detected as German                    |          4,312 |
| Total transcription compute time               |        272.5 h |
| Mean processing time per episode               |        222.1 s |
| Chunks used for the recorded models            |        191,183 |
| Episodes represented in the chunk corpus       |          4,400 |
| Median chunk length                            |       97 words |
| 95th-percentile chunk length                   |      231 words |

_Table 15. Persisted corpus snapshot. Values belong to this recorded manifest and these chunk settings, not permanently to the codebase._

Whisper detected German for 97.6% of completed episodes; the remainder are mostly Polish (67) and English (19). The long right tail in the speaker distribution typically indicates diarization fragmentation, jingles, or inserted clips rather than genuinely large panels.

<a id="figure-5"></a>

![Detected episode languages](docs/thesis/figures/fig_language_distribution.png)

_Figure 5. Languages detected by Whisper across the 4,416 completed episodes._

<a id="figure-6"></a>

![Detected speakers per episode](docs/thesis/figures/fig_speakers_per_episode.png)

_Figure 6. Number of anonymous diarization labels per completed episode; the median is 2._

The failure analysis is clear-cut: 342 of the 343 logged failed attempts carry the same FFmpeg `Failed to load audio` error — attrition comes almost entirely from unreadable source files, not from the models ([Section 6.3](#63-stage-2-transcription-diarization-and-gender-analysis)).

## 7.2 The chunk corpus

Stage 3 produced 191,183 chunks from 4,400 episodes — about 43.5 per episode; 16 completed episodes produced no chunk that met the 20-word minimum. The mean chunk holds 118.5 words, the median 97, the 95th percentile 231. The median sits well below the 220-word target because speaker changes close most chunks early — the chunk file is part of the model definition, which is why all comparable runs read the same frozen copy.

<a id="figure-7"></a>

![Chunk length distribution](docs/thesis/figures/fig_chunk_wordcount.png)

_Figure 7. Distribution of chunk lengths in words._

By pitch-based category: 95,898 chunks (50.2%) `male`, 72,934 (38.1%) `female`, 19,190 (10.0%) `borderline`, 3,161 (1.7%) `unknown` — shares of voice pitch in the audio, not of identities.

<a id="figure-8"></a>

![Chunks by pitch-based category](docs/thesis/figures/fig_gender_distribution.png)

_Figure 8. Chunks by perceived vocal gender category._

## 7.3 Topic-model comparison

Eight full-corpus runs are documented, all reading the identical frozen chunk file. All share `max_df` 0.95 except the last, which tightened it to 0.85; the complete specification of every run is in its `run_config.json`.

<a id="table-16"></a>

| Run                              | Embedding | `n_neighbors`/dims | `mcs`/`ms` | Reduction | Runtime |
| -------------------------------- | --------- | -----------------: | ---------: | --------: | ------: |
| `bertopic_minilm_n100_t200`      | MiniLM    |            100 / 5 |     50 / 1 |       200 |  24 min |
| `bertopic_full_n100_t150`        | MiniLM    |            100 / 5 |     50 / 1 |       150 |  91 min |
| `bertopic_full_mcs30`            | MiniLM    |             30 / 5 |     30 / 1 |      none |  43 min |
| `bertopic`                       | MiniLM    |             30 / 5 |     50 / 1 |      none |  43 min |
| `bertopic_mpnet_n100_t200`       | MPNet     |            100 / 5 |     50 / 1 |       200 |  53 min |
| `bertopic_minilm_n100_t200_ms5`  | MiniLM    |            100 / 5 |     50 / 5 |       200 |  24 min |
| `bertopic_e5_mcs50_ms1`          | E5-large  |            50 / 10 |     50 / 1 |      none | 134 min |
| `bertopic_multilingual_e5_large` | E5-large  |            50 / 10 |     80 / 5 |      none | 134 min |

_Table 16. Configurations of the documented full-corpus runs._

<a id="table-17"></a>

| Run                              | Topics excluding `-1` | Outlier rate | Assigned chunks |
| -------------------------------- | --------------------: | -----------: | --------------: |
| `bertopic_minilm_n100_t200`      |                   199 |        51.0% |          93,677 |
| `bertopic_full_n100_t150`        |                   149 |        52.3% |          91,192 |
| `bertopic_full_mcs30`            |                   622 |        56.6% |          82,964 |
| `bertopic`                       |                   370 |        57.5% |          81,241 |
| `bertopic_mpnet_n100_t200`       |                   199 |        61.7% |          73,203 |
| `bertopic_minilm_n100_t200_ms5`  |                   199 |        64.5% |          67,844 |
| `bertopic_e5_mcs50_ms1`          |                   315 |        67.8% |          61,488 |
| `bertopic_multilingual_e5_large` |                   145 |        71.7% |          54,185 |

_Table 17. Documented full-corpus BERTopic results. A lower outlier rate is not sufficient evidence of a better model._

<a id="figure-9"></a>

![Outlier rate across documented BERTopic runs](docs/thesis/figures/fig_outlier_rate_by_run.png)

_Figure 9. Outlier share across the eight documented full-corpus runs._

<a id="figure-10"></a>

![Topic count across documented BERTopic runs](docs/thesis/figures/fig_topic_count_by_run.png)

_Figure 10. Number of non-outlier topics across the same runs._

Read the metrics for what they are: topic count describes granularity (fine insight or fragmentation); the outlier rate describes coverage under caution (a low rate can be bought by absorbing weak documents); assigned chunks measure application coverage, not correctness; runtime matters for repeatability. None alone establishes quality.

## 7.4 Parameter effects

With identical downstream settings, MiniLM reached 51.0% outliers where MPNet reached 61.7% and E5-large 71.7% — larger encoders bought no advantage here, and BGE-M3 could not run at all because its loader requires a newer PyTorch than the recorded GPU stack supports. Raising UMAP `n_neighbors` from 30 to 100 (with reduction) gave fewer, larger topics and the best coverage. Lowering HDBSCAN `min_cluster_size` from 50 to 30 raised the topic count from 370 to 622. Raising `min_samples` from 1 to 5 pushed outliers from 51.0% to 64.5% without changing the reduced topic count. Reduction targets (150/200) make the inventory manageable but are researcher-chosen. Where several settings differ between runs, no effect can be attributed to one parameter alone — that is what the controlled grid search is for.

## 7.5 The selected configuration and its topics

<a id="table-18"></a>

| Metric                            |   Value |
| --------------------------------- | ------: |
| Chunks                            | 191,183 |
| Episodes                          |   4,400 |
| Podcast folders                   |      83 |
| Topics including outlier class    |     200 |
| Substantive topics excluding `-1` |     199 |
| Outlier rate                      |   51.0% |
| Assigned rate                     |   49.0% |

_Table 18. Headline results of the selected configuration `bertopic_minilm_n100_t200` ([Table 13](#table-13))._

The recovered themes match the domain: children, parents, and school; therapy and patient care; masculinity, sexuality, and gender; systemic counselling and reflection; church and religion; democracy and party politics; social media and journalism; housing; volunteering; digitalisation; debt counselling; nutrition and sport; alcohol and substance use. Labels are researcher interpretations of top words plus representative chunks — the model produces only word lists and examples.

One visible property of the word lists: German inflection lets several forms of one word (`kind`, `kinder`, `kindern`) earn separate c-TF-IDF scores. The embeddings are unaffected — chunks cluster correctly regardless of inflection — and the duplication concerns only the displayed labels. Lemmatisation could collapse the variants but would add another model and its errors; it is documented as a limitation instead.

## 7.6 Structure of the unreduced baseline

The unreduced baseline `bertopic` preserves the data-driven structure before any researcher-chosen aggregation: 370 substantive topics, 57.5% outliers (109,942 chunks), a median topic of 108 chunks, a largest topic of 2,447.

<a id="figure-11"></a>

![Baseline topic-size distribution](docs/thesis/figures/fig_baseline_topic_size.png)

_Figure 11. Topic sizes of the unreduced 370-topic baseline are strongly right-skewed._

<a id="figure-12"></a>

![Twenty largest baseline topics](docs/thesis/figures/fig_baseline_top_topics.png)

_Figure 12. The twenty largest baseline topics, labelled by top c-TF-IDF terms._

## 7.7 Validation and quality assurance

Output files existing is not evidence of their correctness. Validation runs on three levels:

- **Procedural.** Every `done` episode has its episode file, segment file, and (originally) debug JSON; manifest counts match files on disk; failures carry error text and attempt counts; zero-chunk episodes are explained by the state file. The counts in [Table 15](#table-15) were re-derived from the Parquet files themselves, and [`audit_missing_speaker_gender.py`](tools/audit_missing_speaker_gender.py) contributes structured issue codes (229 audited rows; [Section 6.3](#63-stage-2-transcription-diarization-and-gender-analysis)).
- **Content.** A stratified sample of episodes (short/long, monologue/interview, with/without music) is rated per transcript window for transcription adequacy, timestamp plausibility, diarization plausibility, and speaker-match plausibility — to catch systematic failures such as repeated hallucinations, which SPoRC counters with repeated-n-gram filtering [[1]](#ref-1). Pitch labels are checked for acoustic plausibility only (do `unknown` cases have low voiced ratios?), never for identity accuracy, which the design cannot measure.
- **Interpretive.** Before a topic is reported, at least five representative chunks are read alongside its top words, its largest contributing podcasts, and its hierarchy neighbours; topics are classed as coherent, mixed, artefact, or uninterpretable. Coherence metrics [[29]](#ref-29) support the grid search but do not replace reading.

Two practical rules keep comparisons honest. First, transformer truncation: chunk length is counted in words but embedded in tokens, so the model's `max_seq_length` must be recorded and any change to chunk boundaries or truncation treated as a new corpus. Second, comparability: topic counts and outlier rates change whenever chunks, ordering, embeddings, stopwords, or caches change — [`compare_bertopic_runs.py`](pipeline/compare_bertopic_runs.py#L104) should compare only runs whose chunk file and row ordering match:

```bash
python pipeline/compare_bertopic_runs.py \
  --root outputs \
  --out outputs/bertopic_run_comparison.csv \
  --top-n 20
```

The static figures above are regenerated with `.venv/bin/python docs/thesis/_make_stats_and_figures.py` when the full outputs are present.

## 7.8 Why there is no single best run

The experiments reveal a three-way trade-off between coverage (how many chunks receive a topic), granularity (how many themes are preserved), and purity (how coherent the topics remain). Every configuration trades one for another. The defensible summary: among the compared configurations, the MiniLM run with broad UMAP neighbourhoods and reduction to ~200 topics provided the best coverage–runtime compromise, and the unreduced baseline was retained for structural inspection. The selection criteria are named; no single metric is objective truth.

# 8. Discussion, Limitations, and Ethics

## 8.1 Discussion

The pipeline keeps each result connected across its data levels: a topic assignment joins to a stable chunk, the chunk locates in one episode and time interval, and the source segments remain available — topic models stay interpretations of an inspectable corpus, not detached labels. Relative to SPoRC [[1]](#ref-1), the project adopts the same data-construction philosophy at a scale one researcher can execute and audit: anonymous speakers instead of role inference, pitch summaries with explicit uncertainty instead of broad prosodic features, BERTopic instead of LDA (a scope decision, not a benchmark result).

The 51% outlier rate is conservatism, not failure: podcast talk genuinely contains non-thematic material, and the rate is not encoder-specific (larger encoders produced higher rates). The embedding ranking (MiniLM best here) is bounded by confounds — encoder geometry interacts with the fixed clustering settings, the BGE-M3 failure was environmental, and no per-encoder tuning was done. Topic labels are constructed summaries whose meaning must be verified in representative chunks, and chunk-level prevalence over-represents long, highly segmented episodes. The corpus is domain-biased by design — appropriate for the research question, wrong to generalise beyond it.

## 8.2 Limitations

- The fyyd index does not cover the whole podcast ecosystem; removed, private, or platform-exclusive episodes are absent [[1]](#ref-1).
- Whisper output is a prediction, not a source transcript; accuracy varies with audio conditions [[2]](#ref-2) [[18]](#ref-18), and segments are not guaranteed sentences or complete turns.
- pyannote performs diarization, not identification [[3]](#ref-3); labels are anonymous and episode-local, and no persistent host/guest identity is inferred.
- Maximum-overlap alignment assigns one speaker even across overlapping voices or speaker transitions.
- F0 categories summarise pitch under uncalibrated thresholds and must never be read as gender identity.
- Episode and chunk identifiers are deterministic under their stated inputs, not content-stable across file moves or rule changes.
- Transformer truncation can make the embedded text shorter than the stored chunk text.
- BERTopic results depend on embeddings, reduction, clustering, vectorization, stopwords, and post-hoc reduction [[7]](#ref-7); automated topic names require review of representative documents.
- Topic evaluation is primarily qualitative; chunk-level prevalence over-represents long episodes.

## 8.3 Ethics

Four principles govern the project. **Lawfulness and proportionality:** collection is limited to publicly accessible metadata and audio needed for the research purpose, consistent with the GDPR's purpose-limitation and data-minimisation principles (Art. 5(1)(b)–(c)) and research safeguards (Art. 89(1)) [[32]](#ref-32). **Pseudonymisation:** speaker identifiers are episode-local model labels, never linked across episodes — risk reduction, not anonymisation (GDPR Art. 4(5)), in line with EDPB guidance [[33]](#ref-33). **Context-sensitive reporting:** public availability is not automatic ethical permission; the AoIR guidelines direct researchers to weigh contextual expectations and the downstream risks of aggregation and searchability [[8]](#ref-8), so transcript material is quoted only where analytically necessary. **Transparency about automated inference:** transcription, diarization, and pitch estimation are probabilistic, and their errors are part of the research object. These commitments align with the IFSW's ethical principles on privacy and the ethical use of technology [[34]](#ref-34). Practically: no audio is redistributed, analysis stays aggregate, no individual-level claims are made, and creators can request exclusion from any published derivative.

# 9. Conclusion and Future Work

This project establishes a reproducible route from decentralized podcast audio to a structured research corpus and exploratory topic models. The implementation separates episode, segment, chunk, and topic levels; retains the links between them; and records failures rather than hiding them. The recorded corpus holds 4,416 processed episodes and 2,039,935 transcript segments; the topic-model input holds 191,183 chunks from 4,400 episodes across 83 podcasts; the selected configuration yields 199 substantive topics at a 51.0% outlier rate, and the themes match the social-work domain of the seed list.

The answers to the research questions, in brief: (1) a manifest-driven architecture with per-episode state, stable identifiers, Parquet outputs, and failure logs turns distributed audio into research artefacts; (2) anonymity, maximum-overlap matching, explicit `Unknown`/`borderline`/`unknown` values, and retained continuous measurements combine the models without overclaiming identity; (3) multilingual MiniLM with broad UMAP neighbourhoods, permissive HDBSCAN density, and reduction to 200 topics was the most interpretable baseline; (4) the outlier rate reflects conservative clustering of genuinely non-thematic talk, and forcing complete coverage would trade topic purity for numbers; (5) the limits — ASR error, diarization error, acoustic-label uncertainty, corpus bias, configuration dependence — are documented and bounded, not removable by more computation.

Future work: quantitative coherence metrics across configurations; human validation of representative chunks with domain experts; a full-coverage clustering comparison for prevalence claims; pitch-threshold calibration on a consented reference set; temporal and cross-podcast analysis; lemmatised versus unlemmatised topic representations; repeated-n-gram hallucination filtering; and — in the direction of the thesis title — using this corpus to fine-tune or further pretrain a BERT-style classifier for supervised analysis of social-work podcast content. The most important artefact for all of it is the fixed chunk file, because it freezes the rows and ordering on which every comparison stands.

# References

1. <a id="ref-1"></a>Litterer, B., Jurgens, D., & Card, D. (2025). [Mapping the Podcast Ecosystem with the Structured Podcast Research Corpus](https://aclanthology.org/2025.acl-long.1222/). _Proceedings of ACL 2025_, 25132–25154.
2. <a id="ref-2"></a>Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023). [Robust Speech Recognition via Large-Scale Weak Supervision](https://proceedings.mlr.press/v202/radford23a.html). _Proceedings of ICML 2023, PMLR 202_, 28492–28518.
3. <a id="ref-3"></a>Bredin, H. (2023). [pyannote.audio 2.1 Speaker Diarization Pipeline: Principle, Benchmark, and Recipe](https://www.isca-archive.org/interspeech_2023/bredin23_interspeech.html). _Proceedings of Interspeech 2023_, 1983–1987.
4. <a id="ref-4"></a>Reimers, N., & Gurevych, I. (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/). _Proceedings of EMNLP-IJCNLP 2019_, 3982–3992.
5. <a id="ref-5"></a>McInnes, L., Healy, J., & Melville, J. (2018). [UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction](https://arxiv.org/abs/1802.03426). _arXiv:1802.03426_.
6. <a id="ref-6"></a>McInnes, L., Healy, J., & Astels, S. (2017). [hdbscan: Hierarchical density based clustering](https://doi.org/10.21105/joss.00205). _Journal of Open Source Software, 2_(11), 205.
7. <a id="ref-7"></a>Grootendorst, M. (2022). [BERTopic: Neural topic modeling with a class-based TF-IDF procedure](https://arxiv.org/abs/2203.05794). _arXiv:2203.05794_.
8. <a id="ref-8"></a>franzke, a. s., Bechmann, A., Zimmer, M., Ess, C., & Association of Internet Researchers. (2020). [Internet Research: Ethical Guidelines 3.0](https://aoir.org/reports/ethics3.pdf).
9. <a id="ref-9"></a>fyyd. (2026). [fyyd Public API Documentation](https://github.com/eazyliving/fyyd-api). Accessed 7 September 2026.
10. <a id="ref-10"></a>Bottomley, A. J. (2015). [Podcasting: A Decade in the Life of a "New" Audio Medium](https://doi.org/10.1080/19376529.2015.1082880). _Journal of Radio & Audio Media, 22_(2), 164–169.
11. <a id="ref-11"></a>Berry, R. (2015). [A Golden Age of Podcasting? Evaluating Serial in the Context of Podcast Histories](https://doi.org/10.1080/19376529.2015.1083363). _Journal of Radio & Audio Media, 22_(2), 170–178.
12. <a id="ref-12"></a>Ofcom. (2025). [Audio Listening in the UK 2025](https://www.ofcom.org.uk/siteassets/resources/documents/research-and-data/data/statistics/2025/audio-report-2025/audio-report-2025.pdf).
13. <a id="ref-13"></a>Edison Research. (2025). [The Infinite Dial 2025](https://www.edisonresearch.com/the-infinite-dial-2025/).
14. <a id="ref-14"></a>Clifton, A., Reddy, S., Yu, Y., et al. (2020). [100,000 Podcasts: A Spoken English Document Corpus](https://aclanthology.org/2020.coling-main.519/). _Proceedings of COLING 2020_, 5903–5917.
15. <a id="ref-15"></a>Ferrer, I., Lorenzetti, L., & Shaw, J. (2020). [Podcasting for Social Justice](https://doi.org/10.1080/02615479.2019.1680619). _Social Work Education, 39_(7), 849–865.
16. <a id="ref-16"></a>Hitchcock, L. I., Sage, T., Lynch, M., & Sage, M. (2021). [Podcasting as a Pedagogical Tool for Experiential Learning in Social Work Education](https://doi.org/10.1080/08841233.2021.1897923). _Journal of Teaching in Social Work, 41_(2), 172–191.
17. <a id="ref-17"></a>Fox, M., & Singer, J. B. (2025). [Podcasting as an Innovative Pedagogical Tool in Social Work Education](https://doi.org/10.3390/socsci14010047). _Social Sciences, 14_(1), 47.
18. <a id="ref-18"></a>Koenecke, A., Choi, A. S. G., Mei, K. X., Schellmann, H., & Sloane, M. (2024). [Careless Whisper: Speech-to-Text Hallucination Harms](https://doi.org/10.1145/3630106.3658996). _Proceedings of ACM FAccT 2024_, 1672–1681.
19. <a id="ref-19"></a>Bredin, H., Yin, R., Coria, J. M., et al. (2020). [pyannote.audio: Neural Building Blocks for Speaker Diarization](https://doi.org/10.1109/ICASSP40776.2020.9052974). _Proceedings of IEEE ICASSP 2020_, 7124–7128.
20. <a id="ref-20"></a>de Cheveigné, A., & Kawahara, H. (2002). [YIN, a Fundamental Frequency Estimator for Speech and Music](https://doi.org/10.1121/1.1458024). _Journal of the Acoustical Society of America, 111_(4), 1917–1930.
21. <a id="ref-21"></a>McFee, B., Raffel, C., Liang, D., et al. (2015). [librosa: Audio and Music Signal Analysis in Python](https://doi.org/10.25080/Majora-7b98e3ed-003). _Proceedings of the 14th Python in Science Conference_, 18–25.
22. <a id="ref-22"></a>Eyben, F., Wöllmer, M., & Schuller, B. (2010). [openSMILE: The Munich Versatile and Fast Open-Source Audio Feature Extractor](https://doi.org/10.1145/1873951.1874246). _Proceedings of ACM Multimedia 2010_, 1459–1462.
23. <a id="ref-23"></a>Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003). [Latent Dirichlet Allocation](https://www.jmlr.org/papers/v3/blei03a.html). _Journal of Machine Learning Research, 3_, 993–1022.
24. <a id="ref-24"></a>Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/). _Proceedings of NAACL-HLT 2019_, 4171–4186.
25. <a id="ref-25"></a>Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). [MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers](https://proceedings.neurips.cc/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html). _Advances in NeurIPS 33_, 5776–5788.
26. <a id="ref-26"></a>Song, K., Tan, X., Qin, T., Lu, J., & Liu, T.-Y. (2020). [MPNet: Masked and Permuted Pre-training for Language Understanding](https://proceedings.neurips.cc/paper/2020/hash/c3a690be93aa602ee2dc0ccab5b7b67e-Abstract.html). _Advances in NeurIPS 33_, 16857–16867.
27. <a id="ref-27"></a>Wang, L., Yang, N., Huang, X., et al. (2022). [Text Embeddings by Weakly-Supervised Contrastive Pre-training](https://arxiv.org/abs/2212.03533). _arXiv:2212.03533_.
28. <a id="ref-28"></a>Chen, J., Xiao, S., Zhang, P., Luo, K., Lian, D., & Liu, Z. (2024). [M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings](https://aclanthology.org/2024.findings-acl.137/). _Findings of ACL 2024_, 2318–2335.
29. <a id="ref-29"></a>Röder, M., Both, A., & Hinneburg, A. (2015). [Exploring the Space of Topic Coherence Measures](https://doi.org/10.1145/2684822.2685324). _Proceedings of WSDM 2015_, 399–408.
30. <a id="ref-30"></a>Lewis, P., Perez, E., Piktus, A., et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html). _Advances in NeurIPS 33_, 9459–9474.
31. <a id="ref-31"></a>Honnibal, M., Montani, I., Van Landeghem, S., & Boyd, A. (2020). [spaCy: Industrial-Strength Natural Language Processing in Python](https://doi.org/10.5281/zenodo.1212303).
32. <a id="ref-32"></a>European Parliament and Council of the European Union. (2016). [Regulation (EU) 2016/679 (General Data Protection Regulation)](https://eur-lex.europa.eu/eli/reg/2016/679/oj). _Official Journal of the European Union, L 119_.
33. <a id="ref-33"></a>European Data Protection Board. (2025). [Guidelines 01/2025 on Pseudonymisation](https://www.edpb.europa.eu/system/files/2025-01/edpb_guidelines_202501_pseudonymisation_en.pdf).
34. <a id="ref-34"></a>International Federation of Social Workers. (2018). [Global Social Work Statement of Ethical Principles](https://www.ifsw.org/global-social-work-statement-of-ethical-principles/).

# Appendix A: repository catalogue

## A.0 Folder structure

```text
podcast_transcribe/
├── acquisition/                   podcast discovery and download code
├── data_sources/                  podcast lists and acquisition inputs
├── docs/thesis/                   extended research documentation and figures
├── outputs/                       generated runtime data (tracked Stage 2 snapshot only)
│   ├── parquet/episodes/          4,416 episode Parquet files
│   ├── parquet/segments/          4,416 segment Parquet files
│   └── state/                     manifest, failure log, audit table
├── pipeline/                      transcription, chunking, and modelling code
├── thesis/                        LaTeX thesis, references, and figures
├── tools/                         audit and reporting utilities
├── requirements.base.txt          Environment A dependencies
├── requirements.venv_bertopic.txt Environment B snapshot
└── README.md                      this document
```

## A.1 Acquisition

| File                                                             | Purpose                                                                                                                                                   |
| ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`acquisition/fyyd_download.py`](acquisition/fyyd_download.py)   | primary acquisition workflow: reads the selected podcast list, resolves podcasts through fyyd, downloads episodes, and writes the JSON acquisition report |
| [`acquisition/rss_download.py`](acquisition/rss_download.py)     | supporting parameterized RSS downloader; not the primary acquisition path for this corpus                                                                 |
| [`acquisition/podigee_scrape.py`](acquisition/podigee_scrape.py) | supporting Podigee enclosure inventory writer; not the primary acquisition path                                                                           |

## A.2 Active podcast pipeline

| File                                                                                                         | Purpose                                                                       |
| ------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------- |
| [`pipeline/pipeline_core.py`](pipeline/pipeline_core.py)                                                     | single-episode transcription, diarization, temporal matching, and F0 analysis |
| [`pipeline/batch_podcast_runner.py`](pipeline/batch_podcast_runner.py)                                       | Stage 2 inventory, state, retries, and persistence                            |
| [`pipeline/run_bertopic_from_manifest.py`](pipeline/run_bertopic_from_manifest.py)                           | resumable chunk construction and one BERTopic training run                    |
| [`pipeline/greedy_grid_search_bertopic_from_chunks.py`](pipeline/greedy_grid_search_bertopic_from_chunks.py) | shared chunk-file selection, embedding cache, and greedy parameter search     |
| [`pipeline/rerun_best_bertopic_from_grid.py`](pipeline/rerun_best_bertopic_from_grid.py)                     | preview or execute a selected grid configuration through the main runner      |
| [`pipeline/compare_bertopic_runs.py`](pipeline/compare_bertopic_runs.py)                                     | compare run sizes, topic counts, assignments, and outlier rates               |
| [`pipeline/bertopic_extra_stopwords.txt`](pipeline/bertopic_extra_stopwords.txt)                             | optional corpus-specific stopword list                                        |

## A.3 Shared and legacy modelling files

| File                                                                                                                 | Purpose and status                                                                    |
| -------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| [`pipeline/bertopic_typisierung.py`](pipeline/bertopic_typisierung.py)                                               | supplies shared BERTopic and name-stopword helpers; its CLI targets a legacy CSV task |
| [`pipeline/greedy_grid_search_bertopic.py`](pipeline/greedy_grid_search_bertopic.py)                                 | earlier grid search for `ziele_combined_optimized`; not a podcast entry point         |
| [`pipeline/greedy_grid_search_bertopic_from_chunks.py.bak`](pipeline/greedy_grid_search_bertopic_from_chunks.py.bak) | backup of the active grid runner with older vectorizer defaults                       |

## A.4 Data sources and utilities

| File                                                                             | Purpose                                                               |
| -------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| [`data_sources/list.xlsx`](data_sources/list.xlsx)                               | selected-podcast list and main input to the fyyd acquisition workflow |
| [`data_sources/redownload_list.xlsx`](data_sources/redownload_list.xlsx)         | supporting source list used only by the RSS utility                   |
| [`data_sources/podigee_episodes.csv`](data_sources/podigee_episodes.csv)         | tracked Podigee enclosure inventory                                   |
| [`tools/audit_missing_speaker_gender.py`](tools/audit_missing_speaker_gender.py) | speaker and F0 completeness audit                                     |
| [`tools/report_directory_usage.py`](tools/report_directory_usage.py)             | directory file-count and size report                                  |

## A.5 Extended research documentation and thesis

[`thesis/`](thesis/) contains the Master's thesis ([`thesis.tex`](thesis/thesis.tex), [`references.bib`](thesis/references.bib), and its [`figures/`](thesis/figures/)); it follows the same chapter structure as this README. [`docs/thesis/`](docs/thesis/) contains earlier extended Markdown chapters, the persisted [`corpus_stats.json`](docs/thesis/corpus_stats.json) behind the numbers in [Chapter 7](#7-results-and-evaluation), the static figures, and the helper scripts that regenerate them.

## A.6 Dependencies and configuration

| File                                                               | Purpose                                                       |
| ------------------------------------------------------------------ | ------------------------------------------------------------- |
| [`requirements.base.txt`](requirements.base.txt)                   | direct clean-install dependencies for acquisition and Stage 2 |
| [`requirements.venv_bertopic.txt`](requirements.venv_bertopic.txt) | full recorded chunking and BERTopic environment               |
| [`.gitignore`](.gitignore)                                         | excludes new audio, runtime outputs, environments, and logs   |
| [`.vscode`](.vscode)                                               | repository formatter preferences                              |
