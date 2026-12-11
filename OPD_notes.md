On-policy distillation (OPD) for document parsing trains a smaller student Vision-Language Model (VLM) by having it generate its own document transcriptions or structured outputs (such as Markdown, HTML, or JSON) and receiving dense, token-level feedback from a stronger teacher model along those exact self-generated paths. [1] (https://www.youtube.com/watch?v=ARRD9itTMgw&t=26), [2] (https://github.com/chrisliu298/awesome-on-policy-distillation), [3] (https://vessl.ai/en/blog/on-policy-distillation-part-1)
Unlike traditional Supervised Fine-Tuning (SFT) or off-policy distillation—where the student only sees ground-truth prefixes—OPD exposes the student to its own mistakes during training, eliminating the exposure bias (train-inference mismatch) that frequently causes layout drift or structural syntax errors in long document parses. [1] (https://sesen.ai/blog/on-policy-distillation), [2] (https://github.com/chrisliu298/awesome-on-policy-distillation)

How the OPD Pipeline Works for Document Parsing

1. Student Rollout: Given a document page image x, the student VLM samples a complete parsing trajectory \(y \sim \pi_\theta(\cdot \mid x)\) using its current weights. [1] (https://verl.readthedocs.io/en/latest/algo/opd.html), [2] (https://vessl.ai/en/blog/on-policy-distillation-part-1)
2. Teacher Forward Pass (Grading): A stronger teacher model processes the same document image and the student's generated sequence in a single parallel forward pass. The teacher does not decode new text; it computes its own next-token probability distribution at every prefix the student produced. [1] (https://vessl.ai/en/blog/on-policy-distillation-part-1), [2] (https://www.youtube.com/watch?v=ARRD9itTMgw&t=26)
3. Token-Level Alignment: The student updates its weights by minimizing the per-token reverse Kullback-Leibler (KL) divergence between its own token probabilities and the teacher's probabilities across the trajectory: [1] (https://verl.readthedocs.io/en/latest/algo/opd.html), [2] (https://vessl.ai/en/blog/on-policy-distillation-part-1)
\(\mathcal{L}_{\text{OPD}}(\theta )=\mathbb{E}_{x,y\sim \pi _{\theta }}\left[\frac{1}{|{}y|{}}\sum _{t=1}^{|{}y|{}}D_{\text{KL}}\big(\pi _{\theta }(\cdot \mid x,y_{<t})\,\|{}\,\pi _{T}(\cdot \mid x,y_{<t})\big)\right]\)

Key Advantages in Document Parsing

• Recovery from Structural Errors. When parsing complex tables, multi-column layouts, or LaTeX formulas, a single misplaced tag can corrupt the rest of the document. Because OPD grades the student's actual rollouts (broken prefixes included), the student learns how to recover mid-sequence rather than spiraling into formatting loops.
• Dense Credit Assignment at Lower Cost. Pure Reinforcement Learning (e.g., GRPO) on document parsing relies on sparse sequence-level rewards (like edit distance or tree-edit distance) at the end of a long page, making it slow to converge. OPD provides a dense signal on every single token, typically converging in a fraction of the GPU hours required for RL. [1] (https://www.youtube.com/watch?v=4l39C6-MZsE&t=1), [2] (https://www.youtube.com/watch?v=ARRD9itTMgw&t=26), [3] (https://sesen.ai/blog/on-policy-distillation)

Document-Specific Challenges & Solutions

• Linguistic-Prior Hallucination: Stronger teacher VLMs often rely heavily on language priors, subtly "autocorrecting" intentional misspellings, serial numbers, or visually ambiguous characters into fluent words that contradict the page image. Recent work on Improving OCR Faithfulness via Gated and Attenuated On-Policy Distillation addresses this by combining sequence-level OCR faithfulness rewards with gated teacher supervision, attenuating the teacher's signal as the student improves so the teacher's linguistic biases do not overwrite visual fidelity. [1] (https://arxiv.org/html/2609.38282v1), [2] (https://openreview.net/forum?id=mxZNlWMech)
• Tokenizer Mismatches Across VLM Families: Standard logit-level OPD requires the student and teacher to share the exact same vocabulary. If you are distilling from a large proprietary or open-weight VLM into a different architecture, tokenizer-agnostic methods like General On-Policy Logit Distillation (GOLD) align distributions via UTF-8 byte offsets and conditional probabilities across mismatched tokenizers. [1] (https://huggingface.co/spaces/HuggingFaceH4/on-policy-distillation), [2] (https://www.youtube.com/watch?v=X3lV-4PyTGY)
• Long-Context Memory Overhead: Full-page document parses easily span thousands of tokens, making full-vocabulary logit storage expensive. Techniques like top-k logit distillation or On-Policy Representation Distillation (OPRD)—which aligns intermediate hidden states prior to the language model head—substantially cut actor-update memory and speed up training. [1] (https://arxiv.org/html/2606.06021v1)


## Paper: Improving OCR Faithfulness via Gated and Attenuated On-Policy Distillation (https://arxiv.org/html/2609.38282v1)
## Repo: https://github.com/chrisliu298/awesome-on-policy-distillation

## Papers & Repos:
1. https://arxiv.org/html/2605.24530v1
2. https://github.com/marcel-lamott/SlimDoc
3. https://aclanthology.org/2026.docinsights-1.26/
4. https://arxiv.org/abs/2611.12016

   
