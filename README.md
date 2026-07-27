A cross-scale evaluation of pathology foundation models: do encoders pretrained on H&E tissue whole-slide images represent individual cells?

This repo contains the code to extract frozen features from tissue-pretrained, cell-pretrained, and general-purpose encoders under a single matched protocol, and to evaluate them across three arms — H&E tissue, H&E nuclei, and Romanowsky-stained blood cells — at task scales from morphological attributes to cell type to patient-level diagnosis.

Expect: encoder wrappers, dataset loaders with harmonized labels, a shared feature-extraction pipeline, probing and MIL evaluation, and scripts to reproduce all tables and figures.

#### Setting up the environment
please set up two different environments for a group of models (so that no conflicts in packages may appear). Follow the instructions in the requirements file