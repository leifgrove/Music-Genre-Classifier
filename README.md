# Music-Genre-Classifier
Repository for Music Genre Classifier code. OSU Senior Project 2026-2027

Genrify is a music genre classifier

The Audio Spectrum Transformer in the AST folder has been trained on the GTZAN dataset as a prototype
The AST-Jamendo folder contains the prototype model of the AST ready to train on the 
Jamendo dataset. An initial smoke test has been performed on this model, to verify functionality, 
however the model remains untrained until it is installed on the cloud server. The dataset is hosted by Hugging Face, is hundreds of gigabytes in size,
and the model will stream necessary audio files from the Hugging Face repository for training. 