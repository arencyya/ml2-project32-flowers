| name | objective | schedule | sampler | sampler_steps | ema | fid | kid_mean | kid_std | sec_per_1000_images | frac_gen_closer_than_p5_test |
|---|---|---|---|---|---|---|---|---|---|---|
| cosine_s0_ddim10 | ddpm | cosine | ddim | 10 | True | 151.4 |  |  | 51.49 | 0.07182 |
| cosine_s0_ddim20 | ddpm | cosine | ddim | 20 | True | 129.7 |  |  | 102.5 | 0.0633 |
| cosine_noattn_ddim50 | ddpm | cosine | ddim | 50 | True | 131.6 |  |  | 211.1 | 0.06634 |
| cosine_noema_ddim50 | ddpm | cosine | ddim | 50 | False | 136.1 |  |  | 256.6 | 0.05904 |
| cosine_noflip_ddim50 | ddpm | cosine | ddim | 50 | True | 126.3 |  |  | 246.8 | 0.0566 |
| cosine_s0_ddim50 | ddpm | cosine | ddim | 50 | True | 124 | 0.07799 | 0.002959 | 243.9 | 0.056 |
| cosine_s0_ddim100 | ddpm | cosine | ddim | 100 | True | 125.4 |  |  | 511.5 | 0.056 |
| linear_s0_ddim10 | ddpm | linear | ddim | 10 | True | 164.2 |  |  | 51.58 | 0.08764 |
| linear_s0_ddim20 | ddpm | linear | ddim | 20 | True | 127.3 |  |  | 102.7 | 0.06817 |
| linear_s0_ddim50 | ddpm | linear | ddim | 50 | True | 111.6 | 0.06683 | 0.002493 | 255.2 | 0.05539 |
| linear_s0_ddim100 | ddpm | linear | ddim | 100 | True | 110 |  |  | 511.5 | 0.05113 |
| flow_s0_euler5 | flow | cosine | euler | 5 | True | 68.98 |  |  | 26.79 | 0.9154 |
| flow_s0_euler10 | flow | cosine | euler | 10 | True | 56.56 |  |  | 51.76 | 0.2745 |
| flow_s0_euler20 | flow | cosine | euler | 20 | True | 56.33 | 0.04223 | 0.003043 | 102.9 | 0.07243 |
| flow_s0_euler50 | flow | cosine | euler | 50 | True | 56.06 |  |  | 257.4 | 0.03408 |
