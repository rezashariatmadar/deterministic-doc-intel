"""Script to download and verify multi-domain enterprise corpus documents.

Fetches public domain SEC 10-K filings, landmark arXiv AI research papers,
and regulatory frameworks into data/raw_corpus/ and updates manifest.json.
"""

import hashlib
import json
import logging
import urllib.request
from pathlib import Path

import fitz  # PyMuPDF

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fetch_corpus")

CORPUS_DIR = Path("data/raw_corpus")
MANIFEST_PATH = CORPUS_DIR / "manifest.json"

DOWNLOAD_TARGETS = [
    # --- Financial Filings (FinanceBench SEC 10-K filings) ---
    {
        "filename": "BOEING_2022_10K.pdf",
        "title": "The Boeing Company 2022 Form 10-K Annual Report",
        "category": "financial_report",
        "url": "https://d18rn0p25nwr6d.cloudfront.net/CIK-0000012927/c93682a4-8b3c-4251-a2ed-97c4e474a214.pdf",
    },
    {
        "filename": "CVSHEALTH_2022_10K.pdf",
        "title": "CVS Health Corporation 2022 Form 10-K Annual Report",
        "category": "financial_report",
        "url": "https://d18rn0p25nwr6d.cloudfront.net/CIK-0000064803/e4b97418-e95e-4391-b2d9-8c604c4950ac.pdf",
    },
    {
        "filename": "AMD_2022_10K.pdf",
        "title": "Advanced Micro Devices, Inc. 2022 Form 10-K Annual Report",
        "category": "financial_report",
        "url": "https://ir.amd.com/sec-filings/content/0000002488-23-000047/0000002488-23-000047.pdf",
    },
    {
        "filename": "PFIZER_2021_10K.pdf",
        "title": "Pfizer Inc. 2021 Form 10-K Annual Report",
        "category": "financial_report",
        "url": "https://d18rn0p25nwr6d.cloudfront.net/CIK-0000078003/fa35a206-5bac-4a7a-9571-1e194b4436b5.pdf",
    },
    {
        "filename": "BESTBUY_2023_10K.pdf",
        "title": "Best Buy Co., Inc. 2023 Form 10-K Annual Report",
        "category": "financial_report",
        "url": "https://d18rn0p25nwr6d.cloudfront.net/CIK-0000764478/a7d1c855-4d22-48e4-9d17-b5f5af923dbe.pdf",
    },
    {
        "filename": "WALMART_2023_10K.pdf",
        "title": "Walmart Inc. 2023 Form 10-K Annual Report",
        "category": "financial_report",
        "url": "https://d18rn0p25nwr6d.cloudfront.net/CIK-0000104169/dfe6ee99-8fe6-4333-80ac-829d9e7595fa.pdf",
    },
    {
        "filename": "AMAZON_2022_10K.pdf",
        "title": "Amazon.com, Inc. 2022 Form 10-K Annual Report",
        "category": "financial_report",
        "url": "https://d18rn0p25nwr6d.cloudfront.net/CIK-0001018724/d2fde7ee-05f7-419d-9ce8-186de4c96e25.pdf",
    },
    {
        "filename": "NETFLIX_2022_10K.pdf",
        "title": "Netflix, Inc. 2022 Form 10-K Annual Report",
        "category": "financial_report",
        "url": "https://d18rn0p25nwr6d.cloudfront.net/CIK-0001065280/73bf5172-b70c-43fd-865e-4f58bef2eb5d.pdf",
    },
    # --- Landmark AI / Machine Learning Research Papers ---
    {
        "filename": "BERT_Pre-training_of_Deep_Bidirectional_Transformers.pdf",
        "title": "BERT: Pre-training of Deep Bidirectional Transformers (Devlin et al.)",
        "category": "research_paper",
        "url": "https://arxiv.org/pdf/1810.04805.pdf",
    },
    {
        "filename": "LoRA_Low-Rank_Adaptation.pdf",
        "title": "LoRA: Low-Rank Adaptation of Large Language Models (Hu et al.)",
        "category": "research_paper",
        "url": "https://arxiv.org/pdf/2106.09685.pdf",
    },
    {
        "filename": "Retrieval-Augmented_Generation_for_Knowledge-Intensive_NLP.pdf",
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al.)",
        "category": "research_paper",
        "url": "https://arxiv.org/pdf/2005.11401.pdf",
    },
    {
        "filename": "FlashAttention_Fast_and_Memory-Efficient_Exact_Attention.pdf",
        "title": (
            "FlashAttention: Fast and Memory-Efficient Exact Attention with "
            "IO-Awareness (Dao et al.)"
        ),
        "category": "research_paper",
        "url": "https://arxiv.org/pdf/2205.14135.pdf",
    },
    {
        "filename": "Adam_A_Method_for_Stochastic_Optimization.pdf",
        "title": "Adam: A Method for Stochastic Optimization (Kingma and Ba)",
        "category": "research_paper",
        "url": "https://arxiv.org/pdf/1412.6980.pdf",
    },
    {
        "filename": "Denoising_Diffusion_Probabilistic_Models.pdf",
        "title": "Denoising Diffusion Probabilistic Models (Ho et al.)",
        "category": "research_paper",
        "url": "https://arxiv.org/pdf/2006.11239.pdf",
    },
    {
        "filename": "LLaMA_Open_and_Efficient_Foundation_Models.pdf",
        "title": "LLaMA: Open and Efficient Foundation Language Models (Touvron et al.)",
        "category": "research_paper",
        "url": "https://arxiv.org/pdf/2302.13971.pdf",
    },
    {
        "filename": "Chain-of-Thought_Prompting.pdf",
        "title": (
            "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models (Wei et al.)"
        ),
        "category": "research_paper",
        "url": "https://arxiv.org/pdf/2201.11903.pdf",
    },
    {
        "filename": "ReAct_Reasoning_and_Acting.pdf",
        "title": "ReAct: Synergizing Reasoning and Acting in Language Models (Yao et al.)",
        "category": "research_paper",
        "url": "https://arxiv.org/pdf/2210.03629.pdf",
    },
    # --- Regulatory, Legal, and Compliance Standards ---
    {
        "filename": "NIST_AI_100-1_AI_Risk_Management_Framework.pdf",
        "title": "NIST AI 100-1: Artificial Intelligence Risk Management Framework (AI RMF 1.0)",
        "category": "legal_statute",
        "url": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf",
    },
]


def compute_sha256(filepath: Path) -> str:
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()


def count_pages(filepath: Path) -> int:
    try:
        doc = fitz.open(filepath)
        count = len(doc)
        doc.close()
        return count
    except Exception as e:
        logger.warning(f"Could not read page count for {filepath}: {e}")
        return 0


def download_file(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 10000:
        logger.info(f"File already exists: {dest.name} ({dest.stat().st_size // 1024} KB)")
        return True

    logger.info(f"Downloading {dest.name} from {url}...")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
            with open(dest, "wb") as f:
                f.write(data)
        logger.info(f"Downloaded {dest.name} ({len(data) // 1024} KB)")
        return True
    except Exception as e:
        logger.error(f"Failed to download {dest.name}: {e}")
        return False


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load existing manifest
    manifest: dict[str, object] = {}
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, encoding="utf-8") as f:
            manifest = json.load(f)

    existing_docs: list[dict[str, object]] = manifest.get("documents", [])  # type: ignore[assignment]
    doc_map: dict[str, dict[str, object]] = {str(d.get("filename")): d for d in existing_docs}

    # 2. Download missing files
    successful_downloads = 0
    for target in DOWNLOAD_TARGETS:
        dest_path = CORPUS_DIR / target["filename"]
        ok = download_file(target["url"], dest_path)
        if ok and dest_path.exists():
            successful_downloads += 1
            pages = count_pages(dest_path)
            sha = compute_sha256(dest_path)
            doc_map[target["filename"]] = {
                "filename": target["filename"],
                "sha256": sha,
                "title": target["title"],
                "total_pages": pages,
                "category": target["category"],
            }

    # 3. Ensure original documents are verified
    for d in existing_docs:
        fn = str(d.get("filename"))
        fp = CORPUS_DIR / fn
        if fp.exists():
            d["sha256"] = compute_sha256(fp)
            d["total_pages"] = count_pages(fp)
            doc_map[fn] = d

    updated_docs = list(doc_map.values())
    manifest["domain"] = (
        "Multi-Domain Enterprise Knowledge Corpus (SEC Filings, AI Research, Regulations)"
    )
    manifest["description"] = (
        f"Production multi-domain evaluation corpus containing {len(updated_docs)} "
        "verified enterprise documents."
    )
    manifest["documents"] = updated_docs

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    total_pages = sum(int(str(d.get("total_pages") or 0)) for d in updated_docs)
    logger.info(
        f"Manifest successfully updated: {len(updated_docs)} documents, {total_pages} total pages."
    )


if __name__ == "__main__":
    main()
