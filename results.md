| Run | Type | Precision | Recall | F1 | 95% CI for F1 |
|---|---|---:|---:|---:|---:|
| base | PER | 0.0667 | 0.0038 | 0.0072 | 0.0000–0.0198 |
| base | ORG | 0.0556 | 0.0038 | 0.0071 | 0.0000–0.0184 |
| base | LOC | 0.0625 | 0.0016 | 0.0032 | 0.0000–0.0106 |
| base | micro | 0.0619 | 0.0031 | 0.0059 | 0.0010–0.0123 |
| small | PER | 0.4328 | 0.2570 | 0.3225 | 0.2829–0.3634 |
| small | ORG | 0.2334 | 0.3352 | 0.2752 | 0.2394–0.3099 |
| small | LOC | 0.4637 | 0.3746 | 0.4144 | 0.3608–0.4675 |
| small | micro | 0.3543 | 0.3157 | 0.3339 | 0.3072–0.3592 |
| main | PER | 0.3869 | 0.5329 | 0.4483 | 0.4122–0.4843 |
| main | ORG | 0.3667 | 0.4533 | 0.4055 | 0.3635–0.4470 |
| main | LOC | 0.4833 | 0.4951 | 0.4891 | 0.4417–0.5352 |
| main | micro | 0.4070 | 0.4992 | 0.4484 | 0.4234–0.4739 |
| encoder | PER | 0.8410 | 0.9038 | 0.8713 | 0.8423–0.8971 |
| encoder | ORG | 0.6716 | 0.7790 | 0.7213 | 0.6828–0.7582 |
| encoder | LOC | 0.7890 | 0.8404 | 0.8139 | 0.7825–0.8436 |
| encoder | micro | 0.7760 | 0.8497 | 0.8112 | 0.7919–0.8289 |

base produced 838/867 invalid answers (96.66%).

small produced 14/867 invalid answers (1.61%).

Paired micro F1 change against base was +0.3280 (95% interval +0.3018 to +0.3537, clear gain).

main produced 17/867 invalid answers (1.96%).

Paired micro F1 change against base was +0.4425 (95% interval +0.4177 to +0.4686, clear gain).

Main minus small micro F1 was +0.1145 (paired 95% interval +0.0883 to +0.1412).

encoder produced 0/867 invalid answers (0.00%).

Paired micro F1 change against base was +0.8053 (95% interval +0.7852 to +0.8238, clear gain).