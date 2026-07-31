A cross-scale evaluation of pathology foundation models: do encoders pretrained on H&E tissue whole-slide images represent individual cells?

This repo contains the code to extract frozen features from tissue-pretrained, cell-pretrained, and general-purpose encoders under a single matched protocol, and to evaluate them across three arms — H&E tissue, H&E nuclei, and Romanowsky-stained blood cells — at task scales from morphological attributes to cell type to patient-level diagnosis.

Expect: encoder wrappers, dataset loaders with harmonized labels, a shared feature-extraction pipeline, probing and MIL evaluation, and scripts to reproduce all tables and figures.

#### Setting up the environment
please set up two different environments for a group of models (so that no conflicts in packages may appear). Follow the instructions in the requirements 

#### Preparing data
run the preprocess.py file to prepare the different datasets
1. Since WBCAttr and Acevedo dataset use the same images, the same splits were used for val and test, and for the other 3 classes in acevedo that are not included in WBCAttr, we used the lowest numbers of images used ina class and randomly sampled the same number of images from each of the three remaining classes. The remaining images that were not included in the train and val were used for training.

2. The LLM-Helmholtz dataset does not have a predefined split, so a 5-fold split is created using sorting when creating the original dataframe and a fixed seed for the fold split to ensure reproducibility. The data were split patient-wise, to prevent leakage, and since the data of this collection is a patient-wise classification.
To get the 5 folds, run the helmholtzFolds.py after the preprocessing file, where 5 folds will be created fro 

3. The LLD dataset can be included in three different tasks; namely: cell classification, morphology prediction and patient-level leukemia classification, and therefore the csv files were created accordingly. The splits were already provided as 34 and 13 for train and test respectively.

