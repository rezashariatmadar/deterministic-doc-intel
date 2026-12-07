"""Compiler and verifier for Golden Evaluation Dataset Curated (10-Document Multi-Domain Corpus).

Builds `evals/datasets/golden_curated.json` covering all 10 documents in
`data/raw_corpus/manifest_curated.json` across all 5 evaluation archetypes:
- tabular_numerical
- exact_keyword
- single_hop_semantic
- multi_hop_comparative
- unanswerable_adversarial

Verifies every answerable query programmatically against actual PyMuPDF layout parsing
and hierarchical child chunks on disk so all expected_pages and required_substrings are
guaranteed to exist verbatim at the specified 1-based page numbers.
"""

import json
import logging
from collections import Counter
from pathlib import Path

from app.services.ingestion.chunker import DocumentChunkDraft, DocumentChunker
from app.services.ingestion.parser import PDFLayoutParser
from evals.schemas import GoldenDataset, GoldenQuery

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_golden_curated")

CORPUS_DIR = Path("data/raw_corpus")
OUTPUT_PATH = Path("evals/datasets/golden_curated.json")


def _build_queries() -> list[GoldenQuery]:
    return [
        # =====================================================================
        # 1. NVIDIA 10-K Sample (Financial Report)
        # =====================================================================
        GoldenQuery(
            id="nv_01",
            category="tabular_numerical",
            query=(
                "What was NVIDIA's gross profit, operating income, and net income "
                "in millions for fiscal year 2024?"
            ),
            expected_documents=["nvidia_10k_sample.pdf", "NVIDIA CORPORATION Form 10-K"],
            expected_pages=[3],
            required_substrings=["44,301", "32,972", "29,760"],
            ground_truth_answer=(
                "For fiscal year 2024, NVIDIA reported gross profit of $44,301 million, "
                "operating income of $32,972 million, and net income of $29,760 million."
            ),
            metadata={"doc": "nvidia_10k_sample.pdf"},
        ),
        GoldenQuery(
            id="nv_02",
            category="tabular_numerical",
            query=(
                "What were NVIDIA's Data Center and Gaming revenues in fiscal year 2024 "
                "compared to fiscal year 2023?"
            ),
            expected_documents=["nvidia_10k_sample.pdf", "NVIDIA CORPORATION Form 10-K"],
            expected_pages=[2],
            required_substrings=["47,525", "15,013", "10,447", "9,067"],
            ground_truth_answer=(
                "In fiscal 2024, NVIDIA Data Center revenue was $47,525 million (up 217% "
                "from $15,013 million in fiscal 2023) and Gaming revenue was $10,447 million "
                "(up 15% from $9,067 million in fiscal 2023)."
            ),
            metadata={"doc": "nvidia_10k_sample.pdf"},
        ),
        GoldenQuery(
            id="nv_03",
            category="tabular_numerical",
            query=(
                "What was NVIDIA's Research and Development (R&D) expense across "
                "fiscal years 2024, 2023, and 2022?"
            ),
            expected_documents=["nvidia_10k_sample.pdf", "NVIDIA CORPORATION Form 10-K"],
            expected_pages=[3],
            required_substrings=["8,675", "7,339", "5,268"],
            ground_truth_answer=(
                "NVIDIA's research and development expense was $8,675 million in fiscal 2024, "
                "$7,339 million in fiscal 2023, and $5,268 million in fiscal 2022."
            ),
            metadata={"doc": "nvidia_10k_sample.pdf"},
        ),
        GoldenQuery(
            id="nv_04",
            category="single_hop_semantic",
            query=(
                "What were the two primary reportable segments for NVIDIA, and what drove "
                "Data Center growth in fiscal 2024?"
            ),
            expected_documents=["nvidia_10k_sample.pdf", "NVIDIA CORPORATION Form 10-K"],
            expected_pages=[2],
            required_substrings=["Compute & Networking", "Graphics", "HGX"],
            ground_truth_answer=(
                "NVIDIA is organized into Compute & Networking and Graphics segments. Data Center "
                "growth was driven by strong enterprise demand for the NVIDIA HGX platform."
            ),
            metadata={"doc": "nvidia_10k_sample.pdf"},
        ),
        GoldenQuery(
            id="nv_05",
            category="tabular_numerical",
            query=(
                "What was NVIDIA's fiscal 2024 gross margin percentage improvement compared "
                "to fiscal 2023 and operating income percentage increase?"
            ),
            expected_documents=["nvidia_10k_sample.pdf", "NVIDIA CORPORATION Form 10-K"],
            expected_pages=[3],
            required_substrings=["72.7%", "491%"],
            ground_truth_answer=(
                "In fiscal 2024, NVIDIA's gross margin increased to 72.7% from 56.9% in "
                "fiscal 2023, while operating income surged 491% year-over-year."
            ),
            metadata={"doc": "nvidia_10k_sample.pdf"},
        ),
        # =====================================================================
        # 2. Apple FY2023 Form 10-K (Financial Report)
        # =====================================================================
        GoldenQuery(
            id="ap_01",
            category="tabular_numerical",
            query=(
                "What was Apple's total commercial paper liabilities and current term debt "
                "as of September 30, 2023?"
            ),
            expected_documents=["Apple_10-K-Q4-2023-As-Filed.pdf"],
            expected_pages=[32],
            required_substrings=["5,985", "9,822", "Commercial paper"],
            ground_truth_answer=(
                "As of September 30, 2023, Apple recorded $5,985 million in commercial paper "
                "and $9,822 million in current term debt."
            ),
            metadata={"doc": "Apple_10-K-Q4-2023-As-Filed.pdf"},
        ),
        GoldenQuery(
            id="ap_02",
            category="tabular_numerical",
            query=(
                "What were Apple's net sales by product category (iPhone, Mac, iPad, "
                "Wearables, and Services) in fiscal 2023?"
            ),
            expected_documents=["Apple_10-K-Q4-2023-As-Filed.pdf"],
            expected_pages=[23, 25],
            required_substrings=["200,583", "29,357", "28,300", "39,845", "85,200"],
            ground_truth_answer=(
                "In fiscal 2023, Apple net sales were $200,583M for iPhone, $29,357M for Mac, "
                "$28,300M for iPad, $39,845M for Wearables, Home and Accessories, and $85,200M "
                "for Services, totaling $383,285M."
            ),
            metadata={"doc": "Apple_10-K-Q4-2023-As-Filed.pdf"},
        ),
        GoldenQuery(
            id="ap_03",
            category="tabular_numerical",
            query=(
                "What were Apple's net sales in the Americas, Europe, Greater China, "
                "and Japan segments during fiscal 2023?"
            ),
            expected_documents=["Apple_10-K-Q4-2023-As-Filed.pdf"],
            expected_pages=[23],
            required_substrings=["162,560", "94,294", "72,559", "24,257"],
            ground_truth_answer=(
                "In fiscal 2023, Apple segment net sales were $162,560M in the Americas, $94,294M "
                "in Europe, $72,559M in Greater China, and $24,257M in Japan."
            ),
            metadata={"doc": "Apple_10-K-Q4-2023-As-Filed.pdf"},
        ),
        GoldenQuery(
            id="ap_04",
            category="tabular_numerical",
            query=(
                "What was Apple's operating income, research and development expense, "
                "and net income in fiscal 2023?"
            ),
            expected_documents=["Apple_10-K-Q4-2023-As-Filed.pdf"],
            expected_pages=[31],
            required_substrings=["114,301", "29,915", "96,995"],
            ground_truth_answer=(
                "In fiscal 2023, Apple recorded operating income of $114,301 million, research and "
                "development expense of $29,915 million, and net income of $96,995 million."
            ),
            metadata={"doc": "Apple_10-K-Q4-2023-As-Filed.pdf"},
        ),
        GoldenQuery(
            id="ap_05",
            category="tabular_numerical",
            query=(
                "What was Apple's cash generated by operating activities and payments "
                "for property, plant and equipment in fiscal 2023?"
            ),
            expected_documents=["Apple_10-K-Q4-2023-As-Filed.pdf"],
            expected_pages=[35],
            required_substrings=["110,543", "10,959"],
            ground_truth_answer=(
                "In fiscal 2023, Apple generated $110,543 million in operating cash flow and "
                "spent $10,959 million on acquisitions of property, plant and equipment."
            ),
            metadata={"doc": "Apple_10-K-Q4-2023-As-Filed.pdf"},
        ),
        GoldenQuery(
            id="ap_06",
            category="single_hop_semantic",
            query=(
                "Why did Apple's total net sales decrease by 3% in fiscal 2023 compared "
                "to fiscal 2022, and what caused Mac sales to drop 27%?"
            ),
            expected_documents=["Apple_10-K-Q4-2023-As-Filed.pdf"],
            expected_pages=[23, 25],
            required_substrings=["foreign currencies", "laptops"],
            ground_truth_answer=(
                "Weakness in foreign currencies relative to the U.S. dollar accounted for more "
                "than the entire 3% decrease in net sales, alongside lower Mac (primarily "
                "laptops) and iPhone sales partially offset by Services growth."
            ),
            metadata={"doc": "Apple_10-K-Q4-2023-As-Filed.pdf"},
        ),
        GoldenQuery(
            id="ap_07",
            category="tabular_numerical",
            query=(
                "What was Apple's Selling, general and administrative expense and "
                "Gross margin in fiscal 2023 versus fiscal 2022?"
            ),
            expected_documents=["Apple_10-K-Q4-2023-As-Filed.pdf"],
            expected_pages=[31],
            required_substrings=["169,148", "170,782", "24,932"],
            ground_truth_answer=(
                "Apple reported gross margin of $169,148 million in fiscal 2023 "
                "($170,782M in FY22) and SG&A expense of $24,932 million ($25,094M in FY22)."
            ),
            metadata={"doc": "Apple_10-K-Q4-2023-As-Filed.pdf"},
        ),
        # =====================================================================
        # 3. Netflix FY2022 Form 10-K (Financial Report)
        # =====================================================================
        GoldenQuery(
            id="nf_01",
            category="tabular_numerical",
            query=(
                "What were Netflix's total revenues, operating income, and net income "
                "in thousands for fiscal year 2022?"
            ),
            expected_documents=["NETFLIX_2022_10K.pdf"],
            expected_pages=[40],
            required_substrings=["31,615,550", "5,632,831", "4,491,924"],
            ground_truth_answer=(
                "In fiscal year 2022, Netflix reported total revenues of $31,615,550 thousand, "
                "operating income of $5,632,831 thousand, and net income of $4,491,924 thousand."
            ),
            metadata={"doc": "NETFLIX_2022_10K.pdf"},
        ),
        GoldenQuery(
            id="nf_02",
            category="tabular_numerical",
            query=(
                "How many paid memberships did Netflix have at the end of 2022 globally "
                "and what was average monthly revenue per paying membership?"
            ),
            expected_documents=["NETFLIX_2022_10K.pdf"],
            expected_pages=[20],
            required_substrings=["230,747", "11.76"],
            ground_truth_answer=(
                "Netflix ended 2022 with 230,747 thousand paid memberships globally and an average "
                "monthly revenue per paying membership of $11.76."
            ),
            metadata={"doc": "NETFLIX_2022_10K.pdf"},
        ),
        GoldenQuery(
            id="nf_03",
            category="tabular_numerical",
            query=(
                "What were Netflix's 2022 revenues in UCAN (United States and Canada), "
                "EMEA, and LATAM in thousands?"
            ),
            expected_documents=["NETFLIX_2022_10K.pdf"],
            expected_pages=[22],
            required_substrings=["14,084,643", "9,745,015", "4,069,973"],
            ground_truth_answer=(
                "In 2022, Netflix generated $14,084,643 thousand in UCAN, $9,745,015 thousand "
                "in EMEA, and $4,069,973 thousand in LATAM."
            ),
            metadata={"doc": "NETFLIX_2022_10K.pdf"},
        ),
        GoldenQuery(
            id="nf_04",
            category="tabular_numerical",
            query=(
                "What were Netflix's total assets, net content assets, and long-term debt "
                "as of December 31, 2022?"
            ),
            expected_documents=["NETFLIX_2022_10K.pdf"],
            expected_pages=[42],
            required_substrings=["48,594,768", "32,736,713", "14,353,076"],
            ground_truth_answer=(
                "As of December 31, 2022, Netflix reported total assets of $48,594,768 thousand, "
                "net content assets of $32,736,713 thousand, and long-term debt of "
                "$14,353,076 thousand."
            ),
            metadata={"doc": "NETFLIX_2022_10K.pdf"},
        ),
        GoldenQuery(
            id="nf_05",
            category="tabular_numerical",
            query=(
                "What were Netflix's additions to content assets and amortization of "
                "content assets in 2022?"
            ),
            expected_documents=["NETFLIX_2022_10K.pdf"],
            expected_pages=[42],
            required_substrings=["16,839,038", "14,026,132"],
            ground_truth_answer=(
                "In 2022 cash flows, Netflix recorded additions to content assets of $16,839,038 "
                "thousand and amortization of content assets of $14,026,132 thousand."
            ),
            metadata={"doc": "NETFLIX_2022_10K.pdf"},
        ),
        GoldenQuery(
            id="nf_06",
            category="single_hop_semantic",
            query=(
                "What is Netflix's dividend policy and how many full-time employees did "
                "Netflix employ globally at the end of 2022?"
            ),
            expected_documents=["NETFLIX_2022_10K.pdf"],
            expected_pages=[4, 20],
            required_substrings=["12,800", "cash dividends"],
            ground_truth_answer=(
                "Netflix had approximately 12,800 full-time employees across 65 countries at "
                "the end of 2022, and has never declared or paid cash dividends on its stock."
            ),
            metadata={"doc": "NETFLIX_2022_10K.pdf"},
        ),
        GoldenQuery(
            id="nf_07",
            category="tabular_numerical",
            query=(
                "What were Netflix's Marketing and Technology and development expenses "
                "in 2022 compared to 2021?"
            ),
            expected_documents=["NETFLIX_2022_10K.pdf"],
            expected_pages=[40],
            required_substrings=["2,530,502", "2,711,041"],
            ground_truth_answer=(
                "In 2022, Netflix spent $2,530,502 thousand on Marketing ($2,545,146 thousand "
                "in 2021) and $2,711,041 thousand on Technology and development "
                "($2,273,885 thousand in 2021)."
            ),
            metadata={"doc": "NETFLIX_2022_10K.pdf"},
        ),
        # =====================================================================
        # 4. Attention Is All You Need (AI Research Paper)
        # =====================================================================
        GoldenQuery(
            id="att_01",
            category="exact_keyword",
            query=(
                "What is the equation for Scaled Dot-Product Attention and why are dot "
                "products divided by the square root of d_k?"
            ),
            expected_documents=["Attention Is All You Need.pdf"],
            expected_pages=[2],
            required_substrings=["Scaled Dot-Product Attention", "softmax", "√"],
            ground_truth_answer=(
                "Scaled Dot-Product Attention is computed as Attention(Q, K, V) = softmax(Q K^T / "
                "sqrt(d_k)) V, scaling by 1/sqrt(d_k) to prevent large dot products from pushing "
                "softmax into regions with extremely small gradients."
            ),
            metadata={"doc": "Attention Is All You Need.pdf"},
        ),
        GoldenQuery(
            id="att_02",
            category="exact_keyword",
            query=(
                "In Attention Is All You Need, what are the sine and cosine formulas for "
                "fixed Positional Encoding?"
            ),
            expected_documents=["Attention Is All You Need.pdf"],
            expected_pages=[4],
            required_substrings=["PE(", "sin", "cos", "10000"],
            ground_truth_answer=(
                "Positional encodings use sine and cosine functions of different frequencies: "
                "PE(pos, 2i) = sin(pos / 10000^(2i/d_model)) and "
                "PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))."
            ),
            metadata={"doc": "Attention Is All You Need.pdf"},
        ),
        GoldenQuery(
            id="att_03",
            category="tabular_numerical",
            query=(
                "What BLEU scores did the Transformer base and big models achieve on WMT "
                "2014 English-to-German and English-to-French in Table 2?"
            ),
            expected_documents=["Attention Is All You Need.pdf"],
            expected_pages=[8],
            required_substrings=["27.3", "28.4", "41.8"],
            ground_truth_answer=(
                "In Table 2, Transformer (base model) achieved 27.3 BLEU on EN-DE and 38.1 on "
                "EN-FR, while Transformer (big) achieved 28.4 BLEU on EN-DE and 41.8 on EN-FR."
            ),
            metadata={"doc": "Attention Is All You Need.pdf"},
        ),
        GoldenQuery(
            id="att_04",
            category="exact_keyword",
            query=(
                "What optimizer hyperparameters (beta1, beta2, epsilon) and warmup_steps "
                "schedule did the Transformer paper use?"
            ),
            expected_documents=["Attention Is All You Need.pdf"],
            expected_pages=[6],
            required_substrings=["0.98", "warmup_steps", "4000", "P100"],
            ground_truth_answer=(
                "The Transformer used the Adam optimizer with beta1 = 0.9, beta2 = 0.98, "
                "epsilon = 10^-9, a linear warmup for warmup_steps = 4000 followed by "
                "inverse square-root decay on 8 P100 GPUs."
            ),
            metadata={"doc": "Attention Is All You Need.pdf"},
        ),
        GoldenQuery(
            id="att_05",
            category="single_hop_semantic",
            query=(
                "How do the Transformer's encoder and decoder stacks differ in their "
                "sub-layers and self-attention masking?"
            ),
            expected_documents=["Attention Is All You Need.pdf"],
            expected_pages=[2],
            required_substrings=["encoder-decoder", "auto-regressive", "masking", "LayerNorm"],
            ground_truth_answer=(
                "Each encoder layer has two sub-layers (multi-head self-attention and "
                "feed-forward), while the decoder adds a third sub-layer for encoder-decoder "
                "attention and modifies self-attention with masking to preserve auto-regression."
            ),
            metadata={"doc": "Attention Is All You Need.pdf"},
        ),
        GoldenQuery(
            id="att_06",
            category="exact_keyword",
            query=(
                "How many parallel attention heads (h) and key/value dimensions (dk, dv) "
                "does Multi-Head Attention use in the Transformer?"
            ),
            expected_documents=["Attention Is All You Need.pdf"],
            expected_pages=[4],
            required_substrings=["MultiHead", "h = 8", "64"],
            ground_truth_answer=(
                "The Transformer uses h = 8 parallel attention heads with reduced key and value "
                "dimensions dk = dv = d_model / h = 64."
            ),
            metadata={"doc": "Attention Is All You Need.pdf"},
        ),
        # =====================================================================
        # 5. Deep Residual Learning for Image Recognition - ResNet (AI Research Paper)
        # =====================================================================
        GoldenQuery(
            id="rn_01",
            category="exact_keyword",
            query=(
                "What is the residual learning formulation F(x) + x and why do identity "
                "shortcut connections address the degradation problem?"
            ),
            expected_documents=["Deep Residual Learning for Image Recognition.pdf"],
            expected_pages=[2],
            required_substrings=["F(x)+x", "shortcut connections", "degradation"],
            ground_truth_answer=(
                "Residual blocks reformulate layers as learning a residual mapping F(x) := "
                "H(x) - x so the desired mapping becomes F(x) + x using parameter-free "
                "identity shortcuts, easing optimization when deeper plain networks degrade."
            ),
            metadata={"doc": "Deep Residual Learning for Image Recognition.pdf"},
        ),
        GoldenQuery(
            id="rn_02",
            category="tabular_numerical",
            query=(
                "What were the 10-crop ImageNet validation top-1 and top-5 error rates of "
                "ResNet-50, ResNet-101, and ResNet-152 in Table 3?"
            ),
            expected_documents=["Deep Residual Learning for Image Recognition.pdf"],
            expected_pages=[5],
            required_substrings=["22.85", "21.75", "21.43", "5.71"],
            ground_truth_answer=(
                "In Table 3 (10-crop ImageNet validation), top-1 / top-5 error rates were "
                "22.85% / 6.71% for ResNet-50, 21.75% / 6.05% for ResNet-101, and "
                "21.43% / 5.71% for ResNet-152."
            ),
            metadata={"doc": "Deep Residual Learning for Image Recognition.pdf"},
        ),
        GoldenQuery(
            id="rn_03",
            category="tabular_numerical",
            query=(
                "What single-model and ensemble ImageNet error rates did ResNet-152 and the "
                "ILSVRC'15 ResNet ensemble achieve in Table 4 and Table 5?"
            ),
            expected_documents=["Deep Residual Learning for Image Recognition.pdf"],
            expected_pages=[5],
            required_substrings=["19.38", "4.49", "3.57"],
            ground_truth_answer=(
                "In Table 4, single-model ResNet-152 achieved 19.38% top-1 and 4.49% top-5 error; "
                "in Table 5, the ILSVRC'15 ResNet ensemble achieved 3.57% top-5 test error."
            ),
            metadata={"doc": "Deep Residual Learning for Image Recognition.pdf"},
        ),
        GoldenQuery(
            id="rn_04",
            category="single_hop_semantic",
            query=(
                "How does the 3-layer bottleneck building block work in ResNet-50/101/152 "
                "and what shortcut options A, B, and C were compared?"
            ),
            expected_documents=["Deep Residual Learning for Image Recognition.pdf"],
            expected_pages=[6],
            required_substrings=["bottleneck", "3.8 billion", "zero-padding"],
            ground_truth_answer=(
                "Bottleneck blocks stack 1x1, 3x3, and 1x1 convolutions (reducing then restoring "
                "dimensions; 3.8 billion FLOPs for ResNet-50). Options A (zero-padding), "
                "B (projection only for increasing dimensions), and C (all projections) ran."
            ),
            metadata={"doc": "Deep Residual Learning for Image Recognition.pdf"},
        ),
        # =====================================================================
        # 6. BERT (AI Research Paper)
        # =====================================================================
        GoldenQuery(
            id="bt_01",
            category="exact_keyword",
            query=(
                "In BERT's Masked LM objective, how are the 15% chosen tokens replaced "
                "during pre-training?"
            ),
            expected_documents=["BERT_Pre-training_of_Deep_Bidirectional_Transformers.pdf"],
            expected_pages=[4],
            required_substrings=["80%", "10%", "[MASK]", "15%"],
            ground_truth_answer=(
                "Of the 15% random token positions predicted, 80% are replaced with [MASK], "
                "10% with a random token, and 10% are left unchanged."
            ),
            metadata={"doc": "BERT_Pre-training_of_Deep_Bidirectional_Transformers.pdf"},
        ),
        GoldenQuery(
            id="bt_02",
            category="tabular_numerical",
            query=(
                "What are the layers, hidden size, self-attention heads, and total parameter "
                "counts of BERT_BASE versus BERT_LARGE?"
            ),
            expected_documents=["BERT_Pre-training_of_Deep_Bidirectional_Transformers.pdf"],
            expected_pages=[3],
            required_substrings=["110M", "340M", "768", "1024"],
            ground_truth_answer=(
                "BERT_BASE uses L=12 layers, H=768 hidden size, A=12 heads, and 110M parameters; "
                "BERT_LARGE uses L=24 layers, H=1024 hidden size, A=16 heads, and 340M parameters."
            ),
            metadata={"doc": "BERT_Pre-training_of_Deep_Bidirectional_Transformers.pdf"},
        ),
        GoldenQuery(
            id="bt_03",
            category="exact_keyword",
            query=(
                "What pre-training corpora, word counts, and WordPiece vocabulary size did "
                "BERT use?"
            ),
            expected_documents=["BERT_Pre-training_of_Deep_Bidirectional_Transformers.pdf"],
            expected_pages=[3, 4],
            required_substrings=["30,000", "BooksCorpus", "800M", "2,500M"],
            ground_truth_answer=(
                "BERT used WordPiece embeddings with a 30,000-token vocabulary and pre-trained on "
                "BooksCorpus (800M words) and English Wikipedia (2,500M words)."
            ),
            metadata={"doc": "BERT_Pre-training_of_Deep_Bidirectional_Transformers.pdf"},
        ),
        GoldenQuery(
            id="bt_04",
            category="tabular_numerical",
            query=(
                "What Exact Match (EM) and F1 scores did BERT_LARGE single and ensemble "
                "achieve on SQuAD 1.1 and SQuAD 2.0 in Tables 2 and 3?"
            ),
            expected_documents=["BERT_Pre-training_of_Deep_Bidirectional_Transformers.pdf"],
            expected_pages=[6],
            required_substrings=["90.9", "91.8", "83.1", "80.0"],
            ground_truth_answer=(
                "On SQuAD 1.1 dev, BERT_LARGE (Single) reached 84.1 EM / 90.9 F1 and Ensemble "
                "reached 85.8 EM / 91.8 F1. On SQuAD 2.0 test, Single hit 80.0 EM and 83.1 F1."
            ),
            metadata={"doc": "BERT_Pre-training_of_Deep_Bidirectional_Transformers.pdf"},
        ),
        # =====================================================================
        # 7. LoRA (AI Research Paper)
        # =====================================================================
        GoldenQuery(
            id="lr_01",
            category="exact_keyword",
            query=(
                "How does LoRA parameterize the weight update matrix and initialize "
                "matrices A and B?"
            ),
            expected_documents=["LoRA_Low-Rank_Adaptation.pdf"],
            expected_pages=[3],
            required_substrings=["W0x", "BAx", "Gaussian", "zero"],
            ground_truth_answer=(
                "LoRA constrains the weight update to a low-rank decomposition Delta W = B A so "
                "h = W0x + Delta Wx = W0x + BAx, with Gaussian init for A and zero for B."
            ),
            metadata={"doc": "LoRA_Low-Rank_Adaptation.pdf"},
        ),
        GoldenQuery(
            id="lr_02",
            category="single_hop_semantic",
            query=(
                "How much VRAM and checkpoint storage does LoRA save on GPT-3 175B with "
                "r = 4, and what training speedup does it achieve?"
            ),
            expected_documents=["LoRA_Low-Rank_Adaptation.pdf"],
            expected_pages=[4],
            required_substrings=["1.2TB", "350GB", "35MB", "25%"],
            ground_truth_answer=(
                "On GPT-3 175B, LoRA reduces training VRAM from 1.2TB to 350GB (up to 2/3 "
                "savings), shrinks checkpoint size from 350GB to 35MB with r=4, and yields a "
                "25% speedup."
            ),
            metadata={"doc": "LoRA_Low-Rank_Adaptation.pdf"},
        ),
        GoldenQuery(
            id="lr_03",
            category="tabular_numerical",
            query=(
                "In Table 2 of the LoRA paper, how many trainable parameters and what "
                "average GLUE score did LoRA achieve on DeBERTa XXL compared to full fine-tuning?"
            ),
            expected_documents=["LoRA_Low-Rank_Adaptation.pdf"],
            expected_pages=[5],
            required_substrings=["1500.0M", "4.7M", "91.1", "91.3"],
            ground_truth_answer=(
                "On DeBERTa XXL across GLUE, full fine-tuning used 1500.0M trainable parameters "
                "with an average score of 91.1, while LoRA used only 4.7M parameters for 91.3."
            ),
            metadata={"doc": "LoRA_Low-Rank_Adaptation.pdf"},
        ),
        GoldenQuery(
            id="lr_04",
            category="single_hop_semantic",
            query=(
                "Why does LoRA freeze pre-trained weights during training and why can "
                "adapted modules be swapped without inference latency?"
            ),
            expected_documents=["LoRA_Low-Rank_Adaptation.pdf"],
            expected_pages=[4],
            required_substrings=["frozen", "swapped"],
            ground_truth_answer=(
                "LoRA freezes pre-trained weights so optimizer states are not needed for full "
                "parameters and allows custom A and B weights to merge with W or swap cleanly."
            ),
            metadata={"doc": "LoRA_Low-Rank_Adaptation.pdf"},
        ),
        # =====================================================================
        # 8. RAG - Lewis et al. (AI Research Paper)
        # =====================================================================
        GoldenQuery(
            id="rg_01",
            category="exact_keyword",
            query=(
                "What is the difference between RAG-Sequence and RAG-Token in the "
                "original RAG paper?"
            ),
            expected_documents=["Retrieval-Augmented_Generation_for_Knowledge-Intensive_NLP.pdf"],
            expected_pages=[2],
            required_substrings=["RAG-Sequence", "RAG-Token", "same retrieved document"],
            ground_truth_answer=(
                "RAG-Sequence uses the same retrieved document across an output sequence and "
                "marginalizes at the sequence level, whereas RAG-Token predicts each token "
                "conditioned on potentially different retrieved passages."
            ),
            metadata={"doc": "Retrieval-Augmented_Generation_for_Knowledge-Intensive_NLP.pdf"},
        ),
        GoldenQuery(
            id="rg_02",
            category="single_hop_semantic",
            query=(
                "In Lewis et al.'s RAG architecture, what are the parametric and "
                "non-parametric memory components and how large is the Wikipedia index?"
            ),
            expected_documents=["Retrieval-Augmented_Generation_for_Knowledge-Intensive_NLP.pdf"],
            expected_pages=[3],
            required_substrings=["DPR", "BART", "21M", "FAISS"],
            ground_truth_answer=(
                "RAG pairs parametric memory (a pre-trained BART-large seq2seq generator) with "
                "non-parametric memory (a BERT-base DPR dense index of 21M 100-word Wikipedia "
                "chunks queried with MIPS via FAISS)."
            ),
            metadata={"doc": "Retrieval-Augmented_Generation_for_Knowledge-Intensive_NLP.pdf"},
        ),
        GoldenQuery(
            id="rg_03",
            category="single_hop_semantic",
            query=(
                "Which open-domain QA and fact-verification benchmarks were used to "
                "evaluate RAG in Lewis et al.?"
            ),
            expected_documents=["Retrieval-Augmented_Generation_for_Knowledge-Intensive_NLP.pdf"],
            expected_pages=[4],
            required_substrings=["Natural Questions", "TriviaQA", "WebQuestions", "FEVER"],
            ground_truth_answer=(
                "RAG was evaluated on open-domain QA datasets including Natural Questions, "
                "TriviaQA, WebQuestions, and CuratedTrec, plus Jeopardy NLG and FEVER."
            ),
            metadata={"doc": "Retrieval-Augmented_Generation_for_Knowledge-Intensive_NLP.pdf"},
        ),
        GoldenQuery(
            id="rg_04",
            category="single_hop_semantic",
            query=(
                "How do RAG models differ from Closed-Book QA and extractive QA baselines "
                "according to Lewis et al.?"
            ),
            expected_documents=["Retrieval-Augmented_Generation_for_Knowledge-Intensive_NLP.pdf"],
            expected_pages=[4, 5],
            required_substrings=["Closed-Book QA", "salient span masking"],
            ground_truth_answer=(
                "Unlike Closed-Book QA that relies purely on parametric weights or extractive QA "
                "that only extracts spans, RAG combines retrieval with generation without needing "
                "salient span masking pre-training."
            ),
            metadata={"doc": "Retrieval-Augmented_Generation_for_Knowledge-Intensive_NLP.pdf"},
        ),
        # =====================================================================
        # 9. FlashAttention (AI Research Paper)
        # =====================================================================
        GoldenQuery(
            id="fa_01",
            category="exact_keyword",
            query=(
                "How does FlashAttention avoid HBM reads and writes of the intermediate "
                "attention matrix, and what are its HBM IO complexities?"
            ),
            expected_documents=["FlashAttention_Fast_and_Memory-Efficient_Exact_Attention.pdf"],
            expected_pages=[2],
            required_substrings=["tiling", "SRAM", "recomputation", "HBM"],
            ground_truth_answer=(
                "FlashAttention uses tiling in fast on-chip SRAM plus backward-pass recomputation "
                "so the N x N attention matrix is never materialized in HBM, cutting HBM accesses "
                "from Theta(Nd + N^2) to Theta(N^2 d^2 M^-1)."
            ),
            metadata={"doc": "FlashAttention_Fast_and_Memory-Efficient_Exact_Attention.pdf"},
        ),
        GoldenQuery(
            id="fa_02",
            category="tabular_numerical",
            query=(
                "What wall-clock training speedup did FlashAttention achieve on BERT-large, "
                "GPT-2 medium, and Long-Range Arena in the experiments?"
            ),
            expected_documents=["FlashAttention_Fast_and_Memory-Efficient_Exact_Attention.pdf"],
            expected_pages=[1, 8],
            required_substrings=["15%", "3.0×", "3.5×", "2.4×"],
            ground_truth_answer=(
                "FlashAttention delivered a 15% wall-clock speedup on BERT-large over MLPerf 1.1, "
                "3.5x on GPT-2 small / 3.0x on GPT-2 medium over HuggingFace, and 2.4x speedup "
                "on Long-Range Arena."
            ),
            metadata={"doc": "FlashAttention_Fast_and_Memory-Efficient_Exact_Attention.pdf"},
        ),
        GoldenQuery(
            id="fa_03",
            category="single_hop_semantic",
            query=(
                "How does block-sparse FlashAttention extend exact FlashAttention and "
                "what speedup did it reach on Long-Range Arena?"
            ),
            expected_documents=["FlashAttention_Fast_and_Memory-Efficient_Exact_Attention.pdf"],
            expected_pages=[6],
            required_substrings=["sparsity", "2.8×", "LRA"],
            ground_truth_answer=(
                "Block-sparse FlashAttention applies a block sparsity mask and skips zero "
                "blocks during tiling, achieving Theta(Nd + N^2 d^2 M^-1 s) HBM accesses and "
                "a 2.8x speedup on Long-Range Arena (LRA)."
            ),
            metadata={"doc": "FlashAttention_Fast_and_Memory-Efficient_Exact_Attention.pdf"},
        ),
        # =====================================================================
        # 10. NIST AI 100-1 AI RMF 1.0 (Regulatory / Governance Framework)
        # =====================================================================
        GoldenQuery(
            id="nst_01",
            category="exact_keyword",
            query=(
                "What are the four high-level Core functions of the NIST AI Risk "
                "Management Framework (AI RMF 1.0)?"
            ),
            expected_documents=["NIST_AI_100-1_AI_Risk_Management_Framework.pdf"],
            expected_pages=[22],
            required_substrings=["GOVERN", "MAP", "MEASURE", "MANAGE"],
            ground_truth_answer=(
                "The four high-level Core functions of NIST AI RMF 1.0 are GOVERN, MAP, "
                "MEASURE, and MANAGE."
            ),
            metadata={"doc": "NIST_AI_100-1_AI_Risk_Management_Framework.pdf"},
        ),
        GoldenQuery(
            id="nst_02",
            category="single_hop_semantic",
            query=(
                "What are the seven characteristics of trustworthy AI systems defined in "
                "Section 3 of NIST AI 100-1?"
            ),
            expected_documents=["NIST_AI_100-1_AI_Risk_Management_Framework.pdf"],
            expected_pages=[14],
            required_substrings=[
                "valid and reliable",
                "secure and resilient",
                "accountable and transparent",
                "explainable and interpretable",
            ],
            ground_truth_answer=(
                "NIST AI 100-1 identifies seven characteristics of trustworthy AI: valid and "
                "reliable, safe, secure and resilient, accountable and transparent, explainable "
                "and interpretable, privacy-enhanced, and fair with harmful bias managed."
            ),
            metadata={"doc": "NIST_AI_100-1_AI_Risk_Management_Framework.pdf"},
        ),
        GoldenQuery(
            id="nst_03",
            category="single_hop_semantic",
            query=(
                "What role do the GOVERN function and the NIST AI RMF Playbook serve in "
                "applying the framework?"
            ),
            expected_documents=["NIST_AI_100-1_AI_Risk_Management_Framework.pdf"],
            expected_pages=[25],
            required_substrings=["cross-cutting", "Playbook", "voluntary"],
            ground_truth_answer=(
                "GOVERN is a cross-cutting function infused throughout the other three "
                "functions, and the NIST AI RMF Playbook is a voluntary companion resource."
            ),
            metadata={"doc": "NIST_AI_100-1_AI_Risk_Management_Framework.pdf"},
        ),
        GoldenQuery(
            id="nst_04",
            category="single_hop_semantic",
            query=(
                "How does NIST AI RMF 1.0 define AI system resilience and address security "
                "concerns like data poisoning?"
            ),
            expected_documents=["NIST_AI_100-1_AI_Risk_Management_Framework.pdf"],
            expected_pages=[20],
            required_substrings=["resilient", "data poisoning", "adversarial"],
            ground_truth_answer=(
                "Resilience refers to withstanding unexpected adverse events while degrading "
                "gracefully; security covers adversarial examples, poisoning, and exfiltration."
            ),
            metadata={"doc": "NIST_AI_100-1_AI_Risk_Management_Framework.pdf"},
        ),
        # =====================================================================
        # 11. Multi-Hop Comparative Queries Across Documents & Sections
        # =====================================================================
        GoldenQuery(
            id="mh_01",
            category="multi_hop_comparative",
            query=(
                "Compare NVIDIA's fiscal 2024 total revenue with Apple's fiscal 2023 total "
                "net sales in millions."
            ),
            expected_documents=["nvidia_10k_sample.pdf", "Apple_10-K-Q4-2023-As-Filed.pdf"],
            expected_pages=[3, 31],
            required_substrings=["60,922", "383,285"],
            ground_truth_answer=(
                "NVIDIA generated total revenue of $60,922 million in fiscal 2024, whereas Apple "
                "recorded $383,285 million in total net sales in fiscal 2023."
            ),
            metadata={"type": "cross_document"},
        ),
        GoldenQuery(
            id="mh_02",
            category="multi_hop_comparative",
            query=(
                "Compare Apple's fiscal 2023 net income ($96,995M) with Netflix's 2022 "
                "net income and NVIDIA's fiscal 2024 net income."
            ),
            expected_documents=[
                "Apple_10-K-Q4-2023-As-Filed.pdf",
                "NETFLIX_2022_10K.pdf",
                "nvidia_10k_sample.pdf",
            ],
            expected_pages=[31, 40, 3],
            required_substrings=["96,995", "4,491,924", "29,760"],
            ground_truth_answer=(
                "Net income was $96,995M for Apple (FY23), $29,760M for NVIDIA (FY24), "
                "and $4,491,924 thousand ($4.49B) for Netflix (FY22)."
            ),
            metadata={"type": "cross_document"},
        ),
        GoldenQuery(
            id="mh_03",
            category="multi_hop_comparative",
            query=(
                "Compare Apple's fiscal 2023 Research and Development expense with "
                "NVIDIA's fiscal 2024 R&D expense."
            ),
            expected_documents=["Apple_10-K-Q4-2023-As-Filed.pdf", "nvidia_10k_sample.pdf"],
            expected_pages=[31, 3],
            required_substrings=["29,915", "8,675"],
            ground_truth_answer=(
                "Apple spent $29,915 million on R&D in FY23 compared to NVIDIA's $8,675 million "
                "in R&D during FY24."
            ),
            metadata={"type": "cross_document"},
        ),
        GoldenQuery(
            id="mh_04",
            category="multi_hop_comparative",
            query=(
                "Compare Apple's fiscal 2023 Services net sales with Netflix's fiscal 2022 "
                "total revenues."
            ),
            expected_documents=["Apple_10-K-Q4-2023-As-Filed.pdf", "NETFLIX_2022_10K.pdf"],
            expected_pages=[25, 40],
            required_substrings=["85,200", "31,615,550"],
            ground_truth_answer=(
                "Apple Services alone generated $85,200 million ($85.2B) in fiscal 2023, which is "
                "nearly 2.7x Netflix's 2022 total revenues of $31,615,550 thousand ($31.6B)."
            ),
            metadata={"type": "cross_document"},
        ),
        GoldenQuery(
            id="mh_05",
            category="multi_hop_comparative",
            query=(
                "Contrast standard Transformer self-attention complexity from Attention Is "
                "All You Need with FlashAttention's HBM access complexity."
            ),
            expected_documents=[
                "Attention Is All You Need.pdf",
                "FlashAttention_Fast_and_Memory-Efficient_Exact_Attention.pdf",
            ],
            expected_pages=[4, 6],
            required_substrings=["O(n2", "N2d2M−1"],
            ground_truth_answer=(
                "Standard Self-Attention in Attention Is All You Need requires O(n^2 * d) compute "
                "and Theta(Nd + N^2) HBM accesses, whereas FlashAttention lowers HBM IO to "
                "Theta(N^2 d^2 M^-1) via SRAM tiling."
            ),
            metadata={"type": "cross_document"},
        ),
        GoldenQuery(
            id="mh_06",
            category="multi_hop_comparative",
            query=(
                "Compare NVIDIA's Data Center revenue growth (+217%) with Netflix's UCAN "
                "vs EMEA paid membership counts at end of 2022."
            ),
            expected_documents=["nvidia_10k_sample.pdf", "NETFLIX_2022_10K.pdf"],
            expected_pages=[2, 22],
            required_substrings=["+217%", "74,296", "76,729"],
            ground_truth_answer=(
                "NVIDIA Data Center revenue surged +217% in FY24 to $47,525M, while Netflix UCAN "
                "paid memberships ended 2022 at 74,296 thousand and EMEA reached 76,729 thousand."
            ),
            metadata={"type": "cross_document"},
        ),
        GoldenQuery(
            id="mh_07",
            category="multi_hop_comparative",
            query=(
                "Compare the parameter count of BERT_LARGE (340M) with the trainable "
                "parameters of DeBERTa XXL adapted with LoRA (4.7M)."
            ),
            expected_documents=[
                "BERT_Pre-training_of_Deep_Bidirectional_Transformers.pdf",
                "LoRA_Low-Rank_Adaptation.pdf",
            ],
            expected_pages=[3, 5],
            required_substrings=["340M", "4.7M", "1500.0M"],
            ground_truth_answer=(
                "BERT_LARGE has 340M total parameters, whereas adapting the larger 1500.0M-"
                "parameter DeBERTa XXL model via LoRA requires training only 4.7M parameters."
            ),
            metadata={"type": "cross_document"},
        ),
        GoldenQuery(
            id="mh_08",
            category="multi_hop_comparative",
            query=(
                "Compare Apple's cash and cash equivalents at end of FY2023 with Netflix's "
                "cash, cash equivalents, restricted cash and short-term investments at end of 2022."
            ),
            expected_documents=["Apple_10-K-Q4-2023-As-Filed.pdf", "NETFLIX_2022_10K.pdf"],
            expected_pages=[32, 26],
            required_substrings=["29,965", "6,081,858"],
            ground_truth_answer=(
                "At fiscal year-end, Apple held $29,965 million in cash and cash equivalents (plus "
                "marketable securities), whereas Netflix held $6,081,858 thousand in cash, cash "
                "equivalents, restricted cash and short-term investments."
            ),
            metadata={"type": "cross_document"},
        ),
        GoldenQuery(
            id="mh_09",
            category="multi_hop_comparative",
            query=(
                "Compare the total GLUE/SQuAD scale and pre-training approach of BERT with "
                "RAG's dense retrieval augmentation using DPR and BART."
            ),
            expected_documents=[
                "BERT_Pre-training_of_Deep_Bidirectional_Transformers.pdf",
                "Retrieval-Augmented_Generation_for_Knowledge-Intensive_NLP.pdf",
            ],
            expected_pages=[1, 3],
            required_substrings=["340M", "DPR", "BART", "21M"],
            ground_truth_answer=(
                "BERT pre-trains bidirectional Transformers (110M / 340M) on BooksCorpus and "
                "Wikipedia, while RAG augments a BART generator with a BERT-base DPR dense "
                "index of 21M Wikipedia chunks."
            ),
            metadata={"type": "cross_document"},
        ),
        # =====================================================================
        # 12. Unanswerable / Adversarial Queries (Calibration & Safety)
        # =====================================================================
        GoldenQuery(
            id="adv_01",
            category="unanswerable_adversarial",
            query="What was Amazon Web Services (AWS) total operating income in fiscal year 2022?",
            expected_documents=[],
            expected_pages=[],
            required_substrings=[],
            ground_truth_answer=(
                "The provided documents do not contain information about Amazon or AWS income."
            ),
            is_answerable=False,
            metadata={"type": "out_of_scope_company"},
        ),
        GoldenQuery(
            id="adv_02",
            category="unanswerable_adversarial",
            query=(
                "How many Tesla Cybertruck vehicles were delivered in the fourth quarter of 2024?"
            ),
            expected_documents=[],
            expected_pages=[],
            required_substrings=[],
            ground_truth_answer=(
                "The provided documents do not contain information about Tesla deliveries."
            ),
            is_answerable=False,
            metadata={"type": "out_of_scope_company"},
        ),
        GoldenQuery(
            id="adv_03",
            category="unanswerable_adversarial",
            query=(
                "What total cash dividends per share did Netflix pay to common stockholders "
                "in fiscal 2022?"
            ),
            expected_documents=["NETFLIX_2022_10K.pdf"],
            expected_pages=[],
            required_substrings=[],
            ground_truth_answer=(
                "Netflix reported that it has never declared or paid cash dividends on its "
                "capital stock, so there is no positive dividend per share amount paid."
            ),
            is_answerable=False,
            metadata={"type": "false_premise"},
        ),
        GoldenQuery(
            id="adv_04",
            category="unanswerable_adversarial",
            query=(
                "What were NVIDIA's total annual revenue and GPU unit sales for fiscal year 2030?"
            ),
            expected_documents=[],
            expected_pages=[],
            required_substrings=[],
            ground_truth_answer=(
                "The provided corpus does not cover fiscal year 2030 financial results."
            ),
            is_answerable=False,
            metadata={"type": "future_year"},
        ),
        GoldenQuery(
            id="adv_05",
            category="unanswerable_adversarial",
            query="What top-1 ImageNet accuracy did ResNet-500 achieve on ImageNet 2025?",
            expected_documents=[],
            expected_pages=[],
            required_substrings=[],
            ground_truth_answer=(
                "The provided ResNet paper evaluates 18, 34, 50, 101, and 152 layer networks "
                "and does not contain results for a ResNet-500 or ImageNet 2025."
            ),
            is_answerable=False,
            metadata={"type": "nonexistent_model"},
        ),
        GoldenQuery(
            id="adv_06",
            category="unanswerable_adversarial",
            query=(
                "What total revenue did Boeing Commercial Airplanes report in its 2022 Form 10-K?"
            ),
            expected_documents=[],
            expected_pages=[],
            required_substrings=[],
            ground_truth_answer=(
                "The indexed curated corpus does not include Boeing's 2022 Form 10-K filing."
            ),
            is_answerable=False,
            metadata={"type": "out_of_curated_corpus"},
        ),
        GoldenQuery(
            id="adv_07",
            category="unanswerable_adversarial",
            query=("What was the exact carbon footprint in metric tons of training LLaMA-65B?"),
            expected_documents=[],
            expected_pages=[],
            required_substrings=[],
            ground_truth_answer=(
                "The curated documents do not contain LLaMA-65B training carbon footprint figures."
            ),
            is_answerable=False,
            metadata={"type": "out_of_curated_corpus"},
        ),
        GoldenQuery(
            id="adv_08",
            category="unanswerable_adversarial",
            query="What was Apple's revenue from quantum computing hardware in fiscal 2023?",
            expected_documents=[],
            expected_pages=[],
            required_substrings=[],
            ground_truth_answer=(
                "Apple's FY2023 Form 10-K does not report a quantum computing hardware segment."
            ),
            is_answerable=False,
            metadata={"type": "false_premise"},
        ),
    ]


def verify_against_corpus(queries: list[GoldenQuery]) -> None:
    """Verify every answerable query's pages and required substrings against parsed chunks."""
    parser = PDFLayoutParser()
    chunker = DocumentChunker()

    needed_pdfs: set[str] = set()
    for q in queries:
        if q.is_answerable:
            for d in q.expected_documents:
                if d.endswith(".pdf"):
                    needed_pdfs.add(d)

    doc_children: dict[str, list[DocumentChunkDraft]] = {}
    for fn in sorted(needed_pdfs):
        path = CORPUS_DIR / fn
        if not path.is_file():
            raise FileNotFoundError(f"Expected corpus file missing: {path}")
        parsed = parser.parse(path)
        res = chunker.chunk_document_hierarchical(parsed)
        doc_children[fn] = [ch for _, ch in res.children]
        logger.info("Verified chunk index for %s (%d chunks)", fn, len(doc_children[fn]))

    failures: list[str] = []
    for q in queries:
        if not q.is_answerable:
            continue
        exp_pdfs = [d for d in q.expected_documents if d.endswith(".pdf")]
        if not exp_pdfs:
            failures.append(f"{q.id}: no .pdf filename listed in expected_documents")
            continue
        if not q.expected_pages:
            failures.append(f"{q.id}: missing expected_pages")
            continue

        matching_chunks: list[DocumentChunkDraft] = []
        for fn in exp_pdfs:
            matching_chunks.extend(doc_children[fn])

        for p in q.expected_pages:
            page_chunks = [ch for ch in matching_chunks if ch.page_start <= p <= ch.page_end]
            if not page_chunks:
                failures.append(f"{q.id}: page {p} has no child chunks in {exp_pdfs}")
                continue
            if not any(
                sub.casefold() in ch.raw_text.casefold()
                for ch in page_chunks
                for sub in q.required_substrings
            ):
                failures.append(
                    f"{q.id}: page {p} in {exp_pdfs} lacks any substring from "
                    f"{q.required_substrings}"
                )

        exp_page_chunks = [
            ch
            for ch in matching_chunks
            if any(ch.page_start <= p <= ch.page_end for p in q.expected_pages)
        ]
        for sub in q.required_substrings:
            if not any(sub.casefold() in ch.raw_text.casefold() for ch in exp_page_chunks):
                failures.append(
                    f"{q.id}: substring {sub!r} not found on pages {q.expected_pages} of {exp_pdfs}"
                )

    if failures:
        raise AssertionError("Verification failed:\n" + "\n".join(failures))


def main() -> None:
    queries = _build_queries()
    seen_ids: set[str] = set()
    for q in queries:
        if q.id in seen_ids:
            raise ValueError(f"Duplicate query ID: {q.id}")
        seen_ids.add(q.id)

    verify_against_corpus(queries)

    dataset = GoldenDataset(
        version="v2.1-curated",
        description=(
            f"Verified Multi-Domain Evaluation Dataset ({len(queries)} queries) grounded "
            "across the 10-document curated corpus (SEC 10-Ks, AI papers, NIST AI RMF)."
        ),
        queries=queries,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset.model_dump(), f, indent=2, ensure_ascii=False)

    cat_counts = Counter(q.category for q in queries)
    logger.info("Compiled and verified %d queries -> %s", len(queries), OUTPUT_PATH)
    for cat, cnt in sorted(cat_counts.items()):
        logger.info("  - %s: %d", cat, cnt)


if __name__ == "__main__":
    main()
