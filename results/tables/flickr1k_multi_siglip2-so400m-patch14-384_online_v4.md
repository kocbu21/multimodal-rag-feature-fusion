Online search on `flickr1k_multi_siglip2-so400m-patch14-384`, 1000 text queries (seed 0), alpha=0.95, text_weight=0.3, rerank Salesforce/blip2-itm-vit-g-coco top_k=64 weight=0.4 itc_weight=0.0, hub_rho=0.125, gpu_sleep_s=0.0

| strategy | R@1 | R@5 | R@10 | MRR@10 | ms/query |
|---|---:|---:|---:|---:|---:|
| hybrid | 82.70 | 95.60 | 98.20 | 88.56 | 13 |
| full | 86.70 | 97.80 | 98.90 | 91.63 | 26 |
| full+rerank | 90.60 | 98.50 | 99.20 | 94.10 | 764 |
