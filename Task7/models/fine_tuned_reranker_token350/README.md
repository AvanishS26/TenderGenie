---
tags:
- sentence-transformers
- cross-encoder
- reranker
- generated_from_trainer
- dataset_size:394
- loss:BinaryCrossEntropyLoss
base_model: cross-encoder/ms-marco-MiniLM-L-6-v2
pipeline_tag: text-ranking
library_name: sentence-transformers
---

# CrossEncoder based on cross-encoder/ms-marco-MiniLM-L-6-v2

This is a [Cross Encoder](https://www.sbert.net/docs/cross_encoder/usage/usage.html) model finetuned from [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) using the [sentence-transformers](https://www.SBERT.net) library. It computes scores for pairs of texts, which can be used for text reranking and semantic search.

## Model Details

### Model Description
- **Model Type:** Cross Encoder
- **Base model:** [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) <!-- at revision 233902d25c440f23af6f7d6e94d2946bac0bee0a -->
- **Maximum Sequence Length:** 512 tokens
- **Number of Output Labels:** 1 label
- **Supported Modality:** Text
<!-- - **Training Dataset:** Unknown -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Documentation:** [Cross Encoder Documentation](https://www.sbert.net/docs/cross_encoder/usage/usage.html)
- **Repository:** [Sentence Transformers on GitHub](https://github.com/huggingface/sentence-transformers)
- **Hugging Face:** [Cross Encoders on Hugging Face](https://huggingface.co/models?library=sentence-transformers&other=cross-encoder)

### Full Model Architecture

```
CrossEncoder(
  (0): Transformer({'transformer_task': 'sequence-classification', 'modality_config': {'text': {'method': 'forward', 'method_output_name': 'logits'}}, 'module_output_name': 'scores', 'architecture': 'BertForSequenceClassification'})
)
```

## Usage

### Direct Usage (Sentence Transformers)

First install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```

Then you can load this model and run inference.
```python
from sentence_transformers import CrossEncoder

# Download from the 🤗 Hub
model = CrossEncoder("cross_encoder_model_id")
# Get scores for pairs of inputs
pairs = [
    ['What is the route, vehicle type and size, total quantity in MT, and GST Reverse Charge Mechanism (RCM) rate for the RINL transportation tender?', 'of the pre - existing labour enactments ( such as the minimum wages act, 1948, the payment of wages act, 1936, the payment of bonus act, 1965, the equal remuneration act, 1976, the payment of gratuity act, 1972, etc. and relevant state rules ) shall continue to remain applicable. the seller / service providers shall, therefore, be responsible for ensuring compliance under : all notified and enforceable provisions of the new labour codes as mentioned hereinabove ; and all operative provisions of the erstwhile labour laws until their complete substitution. all obligations relating to wages, social security, safety, working conditions, industrial relations etc. and any other statutory requirements shall be strictly met by the seller / service provider. any non - compliance shall constitute a breach of the contract and shall entitle the buyer to take appropriate action in accordance with the contract and applicable law. 6 / 7 this bid is governed by the general terms and conditions, conditions stipulated in bid and service level agreement specific to the service, as the case may be, as provided in the marketplace. however, in case of service, if any condition specified in general terms and conditions is contradicted by the conditions stipulated in service level agreement specific to said service, then it will over - ride the conditions in the general terms and conditions. this bid is governed by the सामा0य िनयम शतe / general terms and conditions, conditions stipulated in bid and service level agreement specific to this service as provided in the marketplace. however in case if any condition specified in सामा0य िनयम शतe / general terms and conditions is contradicted by the conditions stipulated in service level'],
    ['What documents must a bidder submit along with the bid for Vendor Code Creation?', "बड ववरण / bid details बड बद होन क तार ख / समय / bid end date / time 19 - 10 - 2026 11 : 00 : 00 बड खलन क तार ख / समय / bid opening date / time 20 - 10 - 2026 11 : 00 : 00 बड पशकश वधता ( बद होन क तार ख स ) / bid offer validity ( from end date ) 180 ( days ) म ालय / रा! य का नाम / ministry / state name ministry of defence वभाग का नाम / department name department of military affairs का नाम / organisation name indian air force काया % लय का नाम / office name * * * * * * * * * * * िशकायत िनवारण क सपक % ववरण / contact details of grievance redressal hod email id : hunter. coolboy @ gov. in buyer email id : smartbravo @ nic. in कल मा ा / total quantity 19915 व'त ( णी / item category phenyl, broom hard, broom soft, harpic, bleaching powder, naphthalene balls, toilet soap, acid, toilet cleaning brush, mopper pochha, wiper, duster cloth, room freshener, glass cleaner colin, liquid soap, odonil, bamboo stick gemarpts म * खोजी - '. / स / searched strings used in gemarpts phenyl gemar"],
    ['When and where is the Pre-Bid Meeting for the Enterprise Level Server tender scheduled?', 'clause. bidders must comply with these terms. 2. forms of emd and pbg bidders can also submit the emd with account payee demand draft in favour of dr. b. borooah cancer institute 6 / 12 payable at guwahati. bidder has to upload scanned copy / proof of the dd along with bid and has to ensure delivery of hardcopy to the buyer within 5 days of bid end date / bid opening date. 3. forms of emd and pbg bidders can also submit the emd with fixed deposit receipt made out or pledged in the name of a / c dr. b. borooah cancer institute, guwahati. the bank should certify on it that the deposit can be withdrawn only on the demand or with the sanction of the pledgee. for release of emd, the fdr will be released in the favour of the bidder by the buyer after making endorsement on the back of the fdr duly signed and stamped along with covering letter. bidder has to upload scanned copy / proof of the fdr along with bid and has to ensure delivery of hardcopy to the buyer within 5 days of bid end date / bid opening date 4. forms of emd and pbg bidders can also submit the emd with banker ’ s cheque in favour of dr. b. borooah cancer institute payable at guwahati. bidder has to upload scanned copy / proof of the bc along with bid and has to ensure delivery of hardcopy to the buyer within 5 days of bid end date / bid opening date. 5. generic actual delivery ( and installation &'],
    ['What are the bidder and OEM average annual turnover requirements, years of past experience required, and whether MSE and Startup relaxations are granted for Bid GEM/2026/B/8128272?', "here to view the file. 3. certificates iso 9001 : the bidder or the oem of the offered products must have iso 9001 certification. 4. certificates bidder's offer is liable to be rejected if they don't upload any of the certificates / documents sought in the bid document, atc and corrigendum if any. 5. certificates the bidder is required to upload, along with the bid, all relevant certificates such as bis licence, type test certificate, approval certificates and other certificates as prescribed in the product specification given in the bid document. 6. oem imported products : in case of imported products, oem or authorized seller of oem should have a registered office in india to provide after sales service support in india. the certificate to this effect should be submitted. 7. service & support escalation matrix for service support : bidder / oem must provide escalation matrix of telephone numbers for service support. 8. service & support dedicated / toll free telephone no. for service support : bidder / oem must have dedicated / toll free telephone no. for service support. 9. service & support availability of service centres : bidder / oem must have a functional service centre in the state of each consignee's location in case of carry - in warranty. ( not applicable in case of goods having on - site warranty ). if service center is not already there at the time of bidding, successful bidder / oem shall have to establish one within 30 days of award of contract. payment shall be released only after submission of documentary evidence of having functional service centre. अ'वीकरण / disclaimer the additional terms"],
    ['Who is eligible to bid and participate in the Reverse Auction, and how should rates be quoted under the Buyer Added ATC clauses in Gem5?', '/ orders to be uploaded along with bid in support of having provided services during each of the financial year. 3. estimated bid value indicated above is being declared solely for the purpose of guidance on emd amount and for determining the eligibility criteria related to turn over, past performance and project / past experience etc. this has no relevance or bearing on the price to be quoted by the bidders and is also not going to have any impact on bid participation. also this is not going to be used as a criteria in determining reasonableness of quoted prices which would be determined by the buyer based on its own assessment of reasonableness and based on competitive prices received in bid / ra process. 4. short duration bid has been published by the buyer with the approval of the competent authority due to emergency procurement of critical products / services. जीएसट क धारा 9 ( 3 ) । / section 9 ( 3 ) of gst where ever rcm is applicable, sellers ( regular gst registered seller who opted out of fcm, unregistered seller, seller registered under composition scheme ) will be forced to put zero gst and gst cess in their bids. buyer will have liability of paying the gst and gst cess to the government on the specified rate mentioned by them in this bid. 5. reverse auction would be conducted amongst all the technically qualified bidders except the highest quoting bidder. the technically qualified highest quoting bidder will not be allowed to participate in ra. however, h - 1 will also be allowed to participate in ra in following cases : i. if number of technically qualified bidders are only 2 or 3. ii. if buyer has chosen to split the bid amongst n sellers, and h'],
]
scores = model.predict(pairs)
print(scores)
# [-10.9923 -10.3705 -10.8077  -8.2652  -1.0118]

# Or rank different texts based on similarity to a single text
ranks = model.rank(
    'What is the route, vehicle type and size, total quantity in MT, and GST Reverse Charge Mechanism (RCM) rate for the RINL transportation tender?',
    [
        'of the pre - existing labour enactments ( such as the minimum wages act, 1948, the payment of wages act, 1936, the payment of bonus act, 1965, the equal remuneration act, 1976, the payment of gratuity act, 1972, etc. and relevant state rules ) shall continue to remain applicable. the seller / service providers shall, therefore, be responsible for ensuring compliance under : all notified and enforceable provisions of the new labour codes as mentioned hereinabove ; and all operative provisions of the erstwhile labour laws until their complete substitution. all obligations relating to wages, social security, safety, working conditions, industrial relations etc. and any other statutory requirements shall be strictly met by the seller / service provider. any non - compliance shall constitute a breach of the contract and shall entitle the buyer to take appropriate action in accordance with the contract and applicable law. 6 / 7 this bid is governed by the general terms and conditions, conditions stipulated in bid and service level agreement specific to the service, as the case may be, as provided in the marketplace. however, in case of service, if any condition specified in general terms and conditions is contradicted by the conditions stipulated in service level agreement specific to said service, then it will over - ride the conditions in the general terms and conditions. this bid is governed by the सामा0य िनयम शतe / general terms and conditions, conditions stipulated in bid and service level agreement specific to this service as provided in the marketplace. however in case if any condition specified in सामा0य िनयम शतe / general terms and conditions is contradicted by the conditions stipulated in service level',
        "बड ववरण / bid details बड बद होन क तार ख / समय / bid end date / time 19 - 10 - 2026 11 : 00 : 00 बड खलन क तार ख / समय / bid opening date / time 20 - 10 - 2026 11 : 00 : 00 बड पशकश वधता ( बद होन क तार ख स ) / bid offer validity ( from end date ) 180 ( days ) म ालय / रा! य का नाम / ministry / state name ministry of defence वभाग का नाम / department name department of military affairs का नाम / organisation name indian air force काया % लय का नाम / office name * * * * * * * * * * * िशकायत िनवारण क सपक % ववरण / contact details of grievance redressal hod email id : hunter. coolboy @ gov. in buyer email id : smartbravo @ nic. in कल मा ा / total quantity 19915 व'त ( णी / item category phenyl, broom hard, broom soft, harpic, bleaching powder, naphthalene balls, toilet soap, acid, toilet cleaning brush, mopper pochha, wiper, duster cloth, room freshener, glass cleaner colin, liquid soap, odonil, bamboo stick gemarpts म * खोजी - '. / स / searched strings used in gemarpts phenyl gemar",
        'clause. bidders must comply with these terms. 2. forms of emd and pbg bidders can also submit the emd with account payee demand draft in favour of dr. b. borooah cancer institute 6 / 12 payable at guwahati. bidder has to upload scanned copy / proof of the dd along with bid and has to ensure delivery of hardcopy to the buyer within 5 days of bid end date / bid opening date. 3. forms of emd and pbg bidders can also submit the emd with fixed deposit receipt made out or pledged in the name of a / c dr. b. borooah cancer institute, guwahati. the bank should certify on it that the deposit can be withdrawn only on the demand or with the sanction of the pledgee. for release of emd, the fdr will be released in the favour of the bidder by the buyer after making endorsement on the back of the fdr duly signed and stamped along with covering letter. bidder has to upload scanned copy / proof of the fdr along with bid and has to ensure delivery of hardcopy to the buyer within 5 days of bid end date / bid opening date 4. forms of emd and pbg bidders can also submit the emd with banker ’ s cheque in favour of dr. b. borooah cancer institute payable at guwahati. bidder has to upload scanned copy / proof of the bc along with bid and has to ensure delivery of hardcopy to the buyer within 5 days of bid end date / bid opening date. 5. generic actual delivery ( and installation &',
        "here to view the file. 3. certificates iso 9001 : the bidder or the oem of the offered products must have iso 9001 certification. 4. certificates bidder's offer is liable to be rejected if they don't upload any of the certificates / documents sought in the bid document, atc and corrigendum if any. 5. certificates the bidder is required to upload, along with the bid, all relevant certificates such as bis licence, type test certificate, approval certificates and other certificates as prescribed in the product specification given in the bid document. 6. oem imported products : in case of imported products, oem or authorized seller of oem should have a registered office in india to provide after sales service support in india. the certificate to this effect should be submitted. 7. service & support escalation matrix for service support : bidder / oem must provide escalation matrix of telephone numbers for service support. 8. service & support dedicated / toll free telephone no. for service support : bidder / oem must have dedicated / toll free telephone no. for service support. 9. service & support availability of service centres : bidder / oem must have a functional service centre in the state of each consignee's location in case of carry - in warranty. ( not applicable in case of goods having on - site warranty ). if service center is not already there at the time of bidding, successful bidder / oem shall have to establish one within 30 days of award of contract. payment shall be released only after submission of documentary evidence of having functional service centre. अ'वीकरण / disclaimer the additional terms",
        '/ orders to be uploaded along with bid in support of having provided services during each of the financial year. 3. estimated bid value indicated above is being declared solely for the purpose of guidance on emd amount and for determining the eligibility criteria related to turn over, past performance and project / past experience etc. this has no relevance or bearing on the price to be quoted by the bidders and is also not going to have any impact on bid participation. also this is not going to be used as a criteria in determining reasonableness of quoted prices which would be determined by the buyer based on its own assessment of reasonableness and based on competitive prices received in bid / ra process. 4. short duration bid has been published by the buyer with the approval of the competent authority due to emergency procurement of critical products / services. जीएसट क धारा 9 ( 3 ) । / section 9 ( 3 ) of gst where ever rcm is applicable, sellers ( regular gst registered seller who opted out of fcm, unregistered seller, seller registered under composition scheme ) will be forced to put zero gst and gst cess in their bids. buyer will have liability of paying the gst and gst cess to the government on the specified rate mentioned by them in this bid. 5. reverse auction would be conducted amongst all the technically qualified bidders except the highest quoting bidder. the technically qualified highest quoting bidder will not be allowed to participate in ra. however, h - 1 will also be allowed to participate in ra in following cases : i. if number of technically qualified bidders are only 2 or 3. ii. if buyer has chosen to split the bid amongst n sellers, and h',
    ]
)
# [{'corpus_id': ..., 'score': ...}, {'corpus_id': ..., 'score': ...}, ...]
```

<!--
### Downstream Usage (Sentence Transformers)

You can finetune this model on your own dataset.

<details><summary>Click to expand</summary>

</details>
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Dataset

#### Unnamed Dataset

* Size: 394 training samples
* Columns: <code>sentence_0</code>, <code>sentence_1</code>, and <code>label</code>
* Approximate statistics based on the first 100 samples:
  |          | sentence_0                                                                         | sentence_1                                                                            | label                                                          |
  |:---------|:-----------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------|:---------------------------------------------------------------|
  | type     | string                                                                             | string                                                                                | float                                                          |
  | modality | text                                                                               | text                                                                                  |                                                                |
  | details  | <ul><li>min: 18 tokens</li><li>mean: 31.36 tokens</li><li>max: 45 tokens</li></ul> | <ul><li>min: 148 tokens</li><li>mean: 336.02 tokens</li><li>max: 352 tokens</li></ul> | <ul><li>min: 0.0</li><li>mean: 0.06</li><li>max: 1.0</li></ul> |
* Samples:
  | sentence_0                                                                                                                                                   | sentence_1                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | label            |
  |:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------|
  | <code>What is the route, vehicle type and size, total quantity in MT, and GST Reverse Charge Mechanism (RCM) rate for the RINL transportation tender?</code> | <code>of the pre - existing labour enactments ( such as the minimum wages act, 1948, the payment of wages act, 1936, the payment of bonus act, 1965, the equal remuneration act, 1976, the payment of gratuity act, 1972, etc. and relevant state rules ) shall continue to remain applicable. the seller / service providers shall, therefore, be responsible for ensuring compliance under : all notified and enforceable provisions of the new labour codes as mentioned hereinabove ; and all operative provisions of the erstwhile labour laws until their complete substitution. all obligations relating to wages, social security, safety, working conditions, industrial relations etc. and any other statutory requirements shall be strictly met by the seller / service provider. any non - compliance shall constitute a breach of the contract and shall entitle the buyer to take appropriate action in accordance with the contract and applicable law. 6 / 7 this bid is governed by the general terms and conditions, condit...</code> | <code>0.0</code> |
  | <code>What documents must a bidder submit along with the bid for Vendor Code Creation?</code>                                                                | <code>बड ववरण / bid details बड बद होन क तार ख / समय / bid end date / time 19 - 10 - 2026 11 : 00 : 00 बड खलन क तार ख / समय / bid opening date / time 20 - 10 - 2026 11 : 00 : 00 बड पशकश वधता ( बद होन क तार ख स ) / bid offer validity ( from end date ) 180 ( days ) म ालय / रा! य का नाम / ministry / state name ministry of defence वभाग का नाम / department name department of military affairs का नाम / organisation name indian air force काया % लय का नाम / office name * * * * * * * * * * * िशकायत िनवारण क सपक % ववरण / contact details of grievance redressal hod email id : hunter. coolboy @ gov. in buyer email id : smartbravo @ nic. in कल मा ा / total quantity 19915 व'त ( णी / item category phenyl, broom hard, broom soft, harpic, bleaching powder, naphthalene balls, toilet soap, acid, toilet cleaning brush, mopper pochha, wiper, duster cloth, room freshener, glass cleaner colin, liquid soap, odonil, bamboo stick gemarpts म * खोजी - '. / स / searched strings used in gemarpts phenyl gemar</code>                    | <code>0.0</code> |
  | <code>When and where is the Pre-Bid Meeting for the Enterprise Level Server tender scheduled?</code>                                                         | <code>clause. bidders must comply with these terms. 2. forms of emd and pbg bidders can also submit the emd with account payee demand draft in favour of dr. b. borooah cancer institute 6 / 12 payable at guwahati. bidder has to upload scanned copy / proof of the dd along with bid and has to ensure delivery of hardcopy to the buyer within 5 days of bid end date / bid opening date. 3. forms of emd and pbg bidders can also submit the emd with fixed deposit receipt made out or pledged in the name of a / c dr. b. borooah cancer institute, guwahati. the bank should certify on it that the deposit can be withdrawn only on the demand or with the sanction of the pledgee. for release of emd, the fdr will be released in the favour of the bidder by the buyer after making endorsement on the back of the fdr duly signed and stamped along with covering letter. bidder has to upload scanned copy / proof of the fdr along with bid and has to ensure delivery of hardcopy to the buyer within 5 days of bid end date /...</code> | <code>0.0</code> |
* Loss: [<code>BinaryCrossEntropyLoss</code>](https://sbert.net/docs/package_reference/cross_encoder/losses.html#binarycrossentropyloss) with these parameters:
  ```json
  {
      "activation_fn": "torch.nn.modules.linear.Identity",
      "pos_weight": null
  }
  ```

### Training Hyperparameters

#### All Hyperparameters
<details><summary>Click to expand</summary>

- `per_device_train_batch_size`: 8
- `num_train_epochs`: 3
- `max_steps`: -1
- `learning_rate`: 5e-05
- `lr_scheduler_type`: linear
- `lr_scheduler_kwargs`: None
- `warmup_steps`: 0
- `optim`: adamw_torch_fused
- `optim_args`: None
- `weight_decay`: 0.0
- `adam_beta1`: 0.9
- `adam_beta2`: 0.999
- `adam_epsilon`: 1e-08
- `optim_target_modules`: None
- `gradient_accumulation_steps`: 1
- `average_tokens_across_devices`: True
- `max_grad_norm`: 1
- `label_smoothing_factor`: 0.0
- `bf16`: False
- `fp16`: False
- `bf16_full_eval`: False
- `fp16_full_eval`: False
- `tf32`: None
- `activation_checkpointing`: False
- `activation_checkpointing_kwargs`: None
- `gradient_checkpointing`: False
- `gradient_checkpointing_kwargs`: None
- `torch_compile`: False
- `torch_compile_backend`: None
- `torch_compile_mode`: None
- `use_liger_kernel`: False
- `liger_kernel_config`: None
- `use_cache`: False
- `neftune_noise_alpha`: None
- `torch_empty_cache_steps`: None
- `auto_find_batch_size`: False
- `log_on_each_node`: True
- `logging_nan_inf_filter`: True
- `include_num_input_tokens_seen`: no
- `log_level`: passive
- `log_level_replica`: warning
- `disable_tqdm`: False
- `project`: huggingface
- `trackio_space_id`: None
- `trackio_bucket_id`: None
- `trackio_static_space_id`: None
- `per_device_eval_batch_size`: 8
- `prediction_loss_only`: True
- `eval_on_start`: False
- `eval_do_concat_batches`: True
- `eval_use_gather_object`: False
- `eval_accumulation_steps`: None
- `include_for_metrics`: []
- `batch_eval_metrics`: False
- `save_only_model`: False
- `save_on_each_node`: False
- `enable_jit_checkpoint`: False
- `push_to_hub`: False
- `hub_private_repo`: None
- `hub_model_id`: None
- `hub_strategy`: every_save
- `hub_always_push`: False
- `hub_revision`: None
- `load_best_model_at_end`: False
- `ignore_data_skip`: False
- `restore_callback_states_from_checkpoint`: False
- `full_determinism`: False
- `seed`: 42
- `data_seed`: None
- `use_cpu`: False
- `accelerator_config`: {'split_batches': False, 'dispatch_batches': None, 'even_batches': True, 'use_seedable_sampler': True, 'non_blocking': False, 'gradient_accumulation_kwargs': None}
- `parallelism_config`: None
- `dataloader_drop_last`: False
- `dataloader_num_workers`: 0
- `dataloader_pin_memory`: True
- `dataloader_persistent_workers`: False
- `dataloader_prefetch_factor`: None
- `dataloader_multiprocessing_context`: None
- `dataloader_in_order`: True
- `remove_unused_columns`: True
- `label_names`: None
- `train_sampling_strategy`: random
- `length_column_name`: length
- `ddp_find_unused_parameters`: None
- `ddp_bucket_cap_mb`: None
- `ddp_broadcast_buffers`: False
- `ddp_static_graph`: None
- `ddp_backend`: None
- `ddp_timeout`: 1800
- `fsdp`: None
- `fsdp_config`: None
- `deepspeed`: None
- `debug`: []
- `skip_memory_metrics`: True
- `do_predict`: False
- `resume_from_checkpoint`: None
- `local_rank`: -1
- `prompts`: None
- `batch_sampler`: batch_sampler
- `multi_dataset_batch_sampler`: proportional
- `router_mapping`: {}
- `learning_rate_mapping`: {}
- `warmup_ratio`: None

</details>

### Training Time
- **Training**: 27.5 seconds

### Framework Versions
- Python: 3.13.7
- Sentence Transformers: 6.3.0
- Transformers: 5.27.1
- PyTorch: 2.11.0+cu130
- Accelerate: 1.16.0
- Datasets: 5.2.0
- Tokenizers: 0.23.3

## Additional Resources

- [Training and Finetuning Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-reranker): the end-to-end guide for training or finetuning Cross Encoder (reranker) models.
- [Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/multimodal-sentence-transformers): use text, image, audio, and video reranker models through the same API.
- [Training and Finetuning Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-multimodal-sentence-transformers): training multimodal Cross Encoders.

## Citation

### BibTeX

#### Sentence Transformers
```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->