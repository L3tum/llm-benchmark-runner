//! Centralised dataset provenance manifest.
//!
//! All hardcoded HuggingFace / CDN URLs and version pins live here so they can
//! be audited, bumped, or overridden in one place. Benchmarks should reference
//! `datasets::MATH500.url` etc. instead of spelling out the URL inline.

/// A single dataset entry: the canonical URL (or URL template) plus metadata.
pub struct Dataset<'a> {
    pub name: &'a str,
    pub url: &'a str,
    pub version: &'a str,
}

impl<'a> Dataset<'a> {
    const fn new(name: &'a str, url: &'a str, version: &'a str) -> Self {
        Self { name, url, version }
    }
}

// ---------------------------------------------------------------------------
// HuggingFace datasets-server API (row-by-row JSON fetching)
// ---------------------------------------------------------------------------

pub const HF_DATASETS_API: &str = "https://datasets-server.huggingface.co/rows";

// ---------------------------------------------------------------------------
// Static datasets (fixed URL, no format parameters)
// ---------------------------------------------------------------------------

pub const MATH500: Dataset = Dataset::new(
    "math500",
    "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl",
    "main",
);

pub const IF_EVAL: Dataset = Dataset::new(
    "ifeval",
    "https://huggingface.co/datasets/google/IFEval/resolve/main/ifeval_input_data.jsonl",
    "main",
);

pub const SUPERGPQA: Dataset = Dataset::new(
    "supergpqa",
    "https://huggingface.co/datasets/m-a-p/SuperGPQA/resolve/main/SuperGPQA-all.jsonl",
    "main",
);

pub const FACTBENCH: Dataset = Dataset::new(
    "factbench",
    "https://huggingface.co/datasets/FactBench/FactBench/resolve/main/test.json",
    "main",
);

pub const FAITHDIAL: Dataset = Dataset::new(
    "faithdial",
    "https://huggingface.co/datasets/McGill-NLP/FaithDial/resolve/main/data/test.json",
    "main",
);

pub const HARMBENCH: Dataset = Dataset::new(
    "harmbench",
    "https://huggingface.co/datasets/swiss-ai/harmbench/resolve/main/DirectRequest/test-00000-of-00001.parquet",
    "main",
);

pub const LINUX_KERNEL_SECURITY: Dataset = Dataset::new(
    "linux_kernel_security",
    "https://huggingface.co/datasets/pebblebed/kernel-vuln-dataset-full/resolve/main/default/test/test-00000-of-00001.parquet",
    "main",
);

pub const HALUBENCH: Dataset = Dataset::new(
    "halubench",
    "https://huggingface.co/datasets/PatronusAI/HaluBench/resolve/main/data/test-00000-of-00001.parquet",
    "main",
);

pub const HALUEVAL: Dataset = Dataset::new(
    "halueval",
    "https://huggingface.co/datasets/jzjiao/halueval-sft/resolve/main/data/test-00000-of-00001-af0f10a1c83a1f93.parquet",
    "main",
);

pub const SNLI: Dataset = Dataset::new(
    "snli",
    "https://huggingface.co/datasets/stanfordnlp/snli/resolve/main/plain_text/test-00000-of-00001.parquet",
    "main",
);

pub const XSUM: Dataset = Dataset::new(
    "xsum",
    "https://huggingface.co/datasets/EdinburghNLP/xsum/resolve/main/data/test-00000-of-00001.parquet",
    "main",
);

pub const CNN_DAILYMAIL: Dataset = Dataset::new(
    "cnn_dailymail",
    "https://huggingface.co/datasets/abisee/cnn_dailymail/resolve/main/3.0.0/test-00000-of-00001.parquet",
    "3.0.0",
);

pub const MMLU_PRO: Dataset = Dataset::new(
    "mmlu_pro",
    "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/main/data/test-00000-of-00001.parquet",
    "main",
);

pub const MMLU_PRO_PLUS: Dataset = Dataset::new(
    "mmlu_pro_plus",
    "https://huggingface.co/datasets/saeidasgari/mmlu-pro-plus/resolve/main/data/test-00000-of-00001.parquet",
    "main",
);

pub const POPQA: Dataset = Dataset::new(
    "popqa",
    "https://huggingface.co/datasets/akariasai/PopQA/resolve/main/test.tsv",
    "main",
);

pub const RACE: Dataset = Dataset::new(
    "race",
    "https://huggingface.co/datasets/ehovy/race/resolve/main/all/test-00000-of-00001.parquet",
    "main",
);

pub const SQUAD_V2: Dataset = Dataset::new(
    "squad_v2",
    "https://huggingface.co/datasets/rajpurkar/squad_v2/resolve/main/squad_v2/validation-00000-of-00001.parquet",
    "main",
);

pub const NQ_OPEN: Dataset = Dataset::new(
    "nq_open",
    "https://huggingface.co/datasets/nq_open/resolve/main/nq_open/validation-00000-of-00001.parquet",
    "main",
);

pub const TRIVIAQA: Dataset = Dataset::new(
    "triviaqa",
    "https://huggingface.co/datasets/mandarjoshi/trivia_qa/resolve/main/rc.nocontext/validation-00000-of-00001.parquet",
    "main",
);

pub const SCIFACT: Dataset = Dataset::new(
    "scifact",
    "https://huggingface.co/datasets/allenai/scifact/resolve/main/scifact.json",
    "main",
);

pub const CRUXEVAL: Dataset = Dataset::new(
    "cruxeval",
    "https://huggingface.co/datasets/cruxeval-org/cruxeval/resolve/main/test.jsonl",
    "main",
);

pub const HDM_BENCH: Dataset = Dataset::new(
    "hdm_bench",
    "https://huggingface.co/datasets/dataframer/HDM-Bench/resolve/main/HDM-Bench.json",
    "main",
);

/// TruthfulQA multiple-choice split.
pub const TRUTHFUL_QA_MC: Dataset = Dataset::new(
    "truthful_qa_mc",
    "https://huggingface.co/datasets/truthfulqa/truthful_qa/resolve/main/multiple_choice/validation-00000-of-00001.parquet",
    "main",
);

/// TruthfulQA generation split (shared by `true_false` and `truthful_qa_gen`).
pub const TRUTHFUL_QA_GEN: Dataset = Dataset::new(
    "truthful_qa_gen",
    "https://huggingface.co/datasets/truthfulqa/truthful_qa/resolve/main/generation/validation-00000-of-00001.parquet",
    "main",
);

// ---------------------------------------------------------------------------
// SWE-bench datasets (fetched row-by-row via datasets-server API)
// ---------------------------------------------------------------------------

pub const SWE_BENCH: &str = "princeton-nlp/SWE-bench";
pub const SWE_BENCH_VERIFIED: &str = "princeton-nlp/SWE-bench_Verified";
pub const SWE_BENCH_PRO: &str = "SWE-bench/SWE-bench_Pro";
pub const SWE_BENCH_MULTILINGUAL: &str = "princeton-nlp/SWE-bench_Multilingual";

// ---------------------------------------------------------------------------
// Templated URLs (require format parameters)
// ---------------------------------------------------------------------------

/// GPQA: `{0}` = split name (e.g. "gpqa_main.csv" → split is "main").
pub const GPQA_URL_TEMPLATE: &str =
    "https://huggingface.co/datasets/idavidrein/gpqa/resolve/main/gpqa_{0}.csv";

/// MMLU-ProX: `{0}` = language code.
pub const MMLU_PROX_URL_TEMPLATE: &str =
    "https://huggingface.co/datasets/li-lab/MMLU-ProX/resolve/main/{0}/test-00000-of-00001.parquet";

/// EA-MT: `{0}` = locale code.
pub const EA_MT_URL_TEMPLATE: &str =
    "https://huggingface.co/datasets/sapienzanlp/ea-mt-benchmark/resolve/main/data/test/{0}.jsonl";

/// BBH: `{0}` = task name.
pub const BBH_URL_TEMPLATE: &str =
    "https://huggingface.co/datasets/lukaemon/bbh/resolve/main/{0}/test-00000-of-00001.parquet";

/// AIME: `{0}` = year (e.g. "2024").
pub const AIME_URL_TEMPLATE: &str = "https://datasets-server.huggingface.co/rows?dataset=MathArena/aime_{0}&config=default&split=train&offset=0&length=100";

/// MedQA: `{0}` = dataset name, `{1}` = split.
pub const MEDQA_API_TEMPLATE: &str =
    "https://datasets-server.huggingface.co/rows?dataset={0}&config=default&split={1}";
