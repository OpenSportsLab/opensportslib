# Feature-pooling experiments

[NetVLAD / NetRVLAD](../../methods/netvlad/index.md) and
[NetVLAD++ / NetRVLAD++](../../methods/netvladpp/index.md) use the same campaign
launcher, staging, logging and publication contracts as RGB localization.

Keep ResNet PCA512 and Baidu feature representations separate. Their dimensions,
feature rates, source encoders and pretrained data are part of the protocol.
The public campaign uses one seed; the original pooling paper's registered target
is a five-seed mean, so a single released score does not establish a matched gap.

Feature training can use the lazy reader to bound RAM while preserving labels and
clip windows. Evaluation loads the validation-selected checkpoint and returns OSL
predictions in memory; saving is explicit. Published versions retain weights,
matching configs, structured histories and named OSL JSON prediction manifests.
