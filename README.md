# ClinicalReTrial: Clinical Trial Redesign with Self-Evolving Agents
[![EMNLP 2026 Findings](https://img.shields.io/badge/EMNLP%202026-Findings-blue.svg)](https://aclanthology.org/2026.findings-emnlp.772/)
[![arXiv](https://img.shields.io/badge/arXiv-2601.00290-b31b1b.svg)](https://arxiv.org/abs/2601.00290)

Code for the paper [ClinicalReTrial: Clinical Trial Redesign with Self-Evolving Agents](https://aclanthology.org/2026.findings-emnlp.772/) (Findings of EMNLP 2026).

## Abstract
Clinical trials constitute a critical yet exceptionally challenging and costly stage of drug development ($2.6B per drug), where protocols are encoded as complex natural language documents, motivating the use of AI systems beyond manual analysis. Existing AI methods accurately predict trial failure, but do not provide actionable remedies. To fill this gap, this paper proposes ClinicalReTrial, a multi-agent system that formulates clinical trial optimization as an iterative redesign problem on textual protocols. Our method integrates failure diagnosis, safety-aware modifications, and candidate evaluation in a closed-loop, reward-driven optimization framework.
Serving the outcome prediction model as a simulation environment, ClinicalReTrial enables low-cost evaluation and dense reward signals for continuous self-improvement. We further propose a hierarchical memory that captures iteration-level feedback within trials and distills transferable redesign patterns across trials. Empirically, ClinicalReTrial turns 56.7% of failed protocols into predicted successes under the simulation environment, with a mean success probability gain of 7.4% at negligible cost ($0.156 per trial). Extensive retrospective case studies further show that ClinicalReTrial recovers clinically meaningful modification patterns that align with real-world expert-driven protocol changes.
![retrial_agent](retrial_agent.png)


## 1. Install Environment

Create your environment using the provided `environment.yaml`:

```bash
conda env create -f environment.yaml
````

```bash
conda activate your_env_name
```


**Important Setups:**
Python 3.12.12
torch: 2.5.1+cu121
transformers: 4.44.0
openai: 2.3.0
faiss: 1.9.0


---

## 2. Prepare Datasets

Go to the following directories and follow the instructions in their respective README files:

* /data/clinicaltrial - most important data
* /data/pubmed - retrieval dataset
* /data/drugbank - retrieval dataset
* /data/disease - retrieval dataset


Make sure all datasets are properly prepared according to the instructions in each subdirectory README.

---

## 3. Check Tools and Initialize OpenAI

1. Run the OpenAI initialization script:

```bash
python agents_base/openai_init.py
```

2. Test the tools usage example:

```bash
python agents_base/tools_use_example.py
```

---

Once these steps are completed, your environment should be ready for running the agents and experiments.

## 4. Run ClinicalReTrial

Run ClinicalReTrial Agent:
```bash
python Retrial_Agent.py
```

## Citation

```bibtex
@inproceedings{xing-etal-2026-clinicalretrial,
    title = "{C}linical{R}e{T}rial: Clinical Trial Redesign with Self-Evolving Agents",
    author = "Xing, Sixue  and
      Wu, Kerui  and
      Xia, Xuanye  and
      He, Haoyu  and
      Jiang, Meng  and
      Chen, Jintai  and
      Fu, Tianfan",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Jessy  and
      Elliott, Desmond",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2026",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-emnlp.772/",
    doi = "10.18653/2026.findings-emnlp.772",
    pages = "16296--16330",
    ISBN = "979-8-89176-462-0"
}
```
