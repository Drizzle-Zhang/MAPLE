# MAPLE: Methylation Age and Disease-risk Prediction through Pairwise LEarning

## Overview
Conventional epigenetic clocks encounter challenges in generalizability, especially when there exist significant batch effects between the training and test datasets, restricting their clinical applicability for aging assessment. Here, we present MAPLE, a robust computational framework for Methylation Age and disease-risk prediction through Pairwise LEarning. MAPLE utilizes pairwise learning to discern the relative relationships between two DNA methylation profiles regarding age or disease risk. It effectively identifies aging- or disease-related biological signals while mitigating technical biases in the data. MAPLE outperforms five competing methods, achieving a median absolute error of 1.6 years across 31 benchmark tests from diverse studies, sequencing platforms, data preprocessing methods, and tissue types. Furthermore, MAPLE excels in assessing aging-related disease risk, with mean AUCs of 0.97 for disease identification and 0.85 for pre-disease status detection. In conclusion, MAPLE represents a reliable tool with great potential for accessing epigenetic age and aging-related disease risk clinically.

## Features
- **Robust Methylation Age Prediction**: Accurately predicts epigenetic age across diverse datasets
- **Disease Risk Assessment**: Evaluates risk scores for cardiovascular disease (CVD) and type 2 diabetes (T2D)
- **Platform Independence**: Compatible with various sequencing platforms and preprocessing methods
- **Technical Bias Mitigation**: Minimizes the impact of batch effects on predictions

## Environment Setup
### Prerequisites
- Python == 3.10  
- R == 4.3.3  
- curl == 7.58.0

### Installation
1. Run the setup script to create the conda environment and install Python & R packages

	```bash
	./SetupEnvironment.sh
	```

2. Activate the conda environment

	```bash
	conda activate maple
	```

3. Verify R package installation
   The script already includes version checks; the final output should look like:

	```bash
	BiocManager installed? TRUE
	Bioconductor release: 
	[1] '3.18'
	Setting options('download.file.method.GEOquery'='auto')
	Setting options('GEOquery.inmemory.gpl'=FALSE)
		 Package Installed Version
	1 data.table      TRUE  1.14.6
	2      minfi      TRUE  1.48.0
	3      ENmix      TRUE  1.38.1
	4       gmqn      TRUE   0.1.0
	```

## Model Checkpoints
To use MAPLE, you’ll need to download the model checkpoints as a compressed archive, extract the archive, and place the extracted model parameters into the "checkpoints" folder.

Download model parameters: [Google Drive](https://drive.google.com/file/d/1cYjp4UqXEgM8QHV2p-qekoadW-37itH8/view?usp=drive_link)

## Inference

1. Preprocess raw DNA methylation data (IDAT → Beta matrix)

   Input: directory of raw IDAT files  
   Output: preprocessed Beta-value matrix

	```bash
	Rscript ./raw_process/idat_process.R \
	  ./examples/RAW \
	  ./examples/input_data/Beta_values.csv
	```

2. Run MAPLE inference on preprocessed data

   Input: Beta-value matrix from preprocessing, CSV with test sample metadata  
   Output: predicted results CSV

	```bash
	python MAPLE_inference.py \
	  --input_path ./examples/input_data/Beta_values.csv \
	  --sample_info ./examples/test_meta.csv \
	  --output_path ./examples/MAPLE_output.csv
	```

3. Output

MAPLE generates a CSV file containing:
- Predicted epigenetic age
- CVD risk score
- T2D risk score

## Disease prediction evaluation

### 1. What we confirmed after Blacklight's feedback

After receiving feedback from [Blacklight](https://blacklight.science/posts/papers-report-rng-data/), we reexamined the source data for [Fig. 4d,e](https://www.nature.com/articles/s43588-025-00939-x/figures/4) and [Fig. 5d,e](https://www.nature.com/articles/s43588-025-00939-x/figures/5) and confirmed the anomalies identified in the review report.

We lost the original evaluation script during repeated migrations of project files between computing clusters and rounds of disk deduplication. We suspect that our prompt to the large language model did not clearly specify what to resample. As a result, the generated evaluation code may have simulated variation directly in the AUROC and AUPRC values and then drawn samples from those simulated values for the calculations. We take responsibility for failing to detect this issue when reviewing the code and checking the results. Without the original script, we cannot confirm this explanation.

### 2. Reanalysis of Figures 4d, 4e, 5d and 5e

We reassembled the test data and used the `ordinary` control scheme to construct an evaluation set with ten control observations per case for each endpoint. We drew 1,000 bootstrap samples with replacement from each set. In each replicate, we used the same observations for MAPLE and the corresponding [Cox regression model](baselines/README.md) to compute the area under the ROC curve (AUROC, Figs. 4d and 5d) and the area under the precision–recall curve (AUPRC, Figs. 4e and 5e). We report the mean across replicates and the 2.5th and 97.5th percentiles. These 95% intervals reflect resampling variability conditional on the initial evaluation set.

All recalculated values fell between 0 and 1. When we paired MAPLE's stroke and type 2 diabetes AUROCs by replicate number, the correlation was 0.001189 in the reanalysis, compared with 0.999961 in the original source tables.

**The relative ranking of MAPLE and Cox matched the original figures in all 12 comparisons across six endpoints and two metrics.** MAPLE had higher mean AUROC and AUPRC for five endpoints. For atherosclerosis, Cox had the higher mean AUROC, and the two mean AUPRCs were nearly equal.

![AUROC for MAPLE, the Cox comparator and Random across six endpoints, with published results above and reproduced results below.](results/auroc-comparison.png)

**AUROC comparison between the published and reproduced results.** *Panels A and B (top row) correspond to Figs. 4d and 5d of the paper, respectively. Panels C and D (bottom row) show the corresponding reproduced results. The left column shows stroke, coronary artery ectasia (CAE) and atherosclerosis (AS). The right column shows type 2 diabetes (T2D), prediabetes (PreD) and systemic insulin resistance (SIR). All four panels use the same y-axis range. Bars show the mean AUROC across 1,000 bootstrap resamples, and error bars span the 2.5th to 97.5th percentiles, as reported in the paper (A and B) or recalculated in the reproduction (C and D). Gray dots in C and D show the AUROC for each resample. In the reproduction, the Cox comparator uses the CSL ensemble for cardiovascular disease (CVD) endpoints and directEpiScore for T2D-related endpoints. In each replicate, Random assigns an independent random score to each distinct sample.*

![AUPRC for MAPLE, the Cox comparator and Random across six endpoints, with published results above and reproduced results below.](results/auprc-comparison.png)

**AUPRC comparison between the published and reproduced results.** *Panels A and B (top row) correspond to Figs. 4e and 5e of the paper, respectively. Panels C and D (bottom row) show the corresponding reproduced results. The left column shows stroke, coronary artery ectasia (CAE) and atherosclerosis (AS). The right column shows type 2 diabetes (T2D), prediabetes (PreD) and systemic insulin resistance (SIR). All four panels use ordinary controls and the same y-axis range. Orange, purple and blue denote MAPLE, the comparator and the random scoring baseline (Random), respectively. In the top row, bars and error bars show the mean AUPRC and 95% intervals reported in the paper. In the bottom row, bars show the mean AUPRC across 1,000 bootstrap resamples, error bars span the 2.5th to 97.5th percentiles, and gray dots show the AUPRC for each resample. In the reproduction, the Cox comparator uses the CSL ensemble for cardiovascular disease (CVD) endpoints and directEpiScore for T2D-related endpoints. In each replicate, Random assigns an independent random score to each distinct sample.*

[Evaluation procedure](evaluation/README.md) · [Individual bootstrap results](results/evaluation/bootstrap.csv) · [Means and intervals](results/evaluation/summary.csv)
