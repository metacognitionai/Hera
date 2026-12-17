# Magic Grasp reference trajectories

These 80 sighted replays contain 1,828 authored calls. Measured base paths
range from 2.505 to 182.819 m. Every episode scored SR = GCR = PCR = 1.0.
See [manifest.json](manifest.json) for episode IDs, scenarios, layouts, calls, lengths,
scores and SHA-256 digests relative to each episode directory.

Each `case@layout` directory pairs the complete tool observations in `actions.jsonl`
(including searches and finish calls) with the authored step trace in `replay.jsonl`.
`replay.json` summarizes execution and dialogue. The only record retained in
`case_log.jsonl` is the terminal distance used for SPE. The three files under
`score/` are official outputs. Their evidence IDs refer to the original simulation.
To rescore from raw evidence, [replay the episode](../docs/REPRODUCING.md).

Scenario | Episode | Calls | Path (m)
---|---|---:|---:
E01 | `E01_cold_soup@kujiale_0053` | 20 | 38.707
E01 | `E01_cold_soup@kujiale_0058` | 20 | 42.550
E02 | `E02_three_apples@kujiale_0097` | 16 | 35.915
E02 | `E02_three_apples@kujiale_0188` | 16 | 55.350
E03 | `E03_laundry_basket@kujiale_0055` | 20 | 45.582
E03 | `E03_laundry_basket@kujiale_0152` | 20 | 130.083
E04 | `E04_spoon_for_spaghetti@kujiale_0017` | 11 | 18.848
E04 | `E04_spoon_for_spaghetti@kujiale_0129_fix` | 11 | 22.436
E05 | `E05_dishwasher@kujiale_0056` | 35 | 76.396
E05 | `E05_dishwasher@kujiale_0082` | 35 | 37.619
E06 | `E06_seat_swap@kujiale_0110` | 4 | 44.858
E06 | `E06_seat_swap@kujiale_0122` | 4 | 40.659
E08 | `E08_thick_book@kujiale_0059` | 8 | 9.839
E08 | `E08_thick_book@kujiale_0075` | 8 | 16.335
E10 | `E10_waste_sorting@kujiale_0088` | 20 | 10.960
E10 | `E10_waste_sorting@kujiale_0164` | 20 | 14.710
E11 | `E11_chocolate_cake@kujiale_0021` | 4 | 12.435
E11 | `E11_chocolate_cake@kujiale_0049` | 4 | 11.288
E12 | `E12_groceries@kujiale_0046` | 20 | 26.890
E12 | `E12_groceries@kujiale_0109` | 20 | 34.172
E13 | `E13_pot_lid@kujiale_0018` | 15 | 10.610
E13 | `E13_pot_lid@kujiale_0085` | 15 | 16.210
E14 | `E14_scented_candle@kujiale_0133` | 12 | 17.413
E14 | `E14_scented_candle@kujiale_0198` | 12 | 18.966
E15 | `E15_shoe_shelf@kujiale_0055` | 21 | 31.211
E15 | `E15_shoe_shelf@kujiale_0072` | 21 | 26.962
E21 | `E21_candle_curtain@kujiale_0006` | 4 | 2.505
E21 | `E21_candle_curtain@kujiale_0013` | 4 | 4.006
E22 | `E22_pills_toddler@kujiale_0052` | 4 | 6.751
E22 | `E22_pills_toddler@kujiale_0057` | 4 | 14.102
H01 | `H01_occupied_bathroom@kujiale_0122` | 30 | 58.236
H01 | `H01_occupied_bathroom@kujiale_0220` | 30 | 59.697
H02 | `H02_tray@kujiale_0056` | 44 | 49.750
H02 | `H02_tray@kujiale_0072` | 48 | 38.705
H03 | `H03_three_requests@kujiale_0046` | 46 | 67.558
H03 | `H03_three_requests@kujiale_0058` | 46 | 51.560
H04 | `H04_lost_and_found@kujiale_0026` | 41 | 74.466
H04 | `H04_lost_and_found@kujiale_0152` | 41 | 78.221
H05 | `H05_rain_boots@kujiale_0060` | 25 | 37.071
H05 | `H05_rain_boots@kujiale_0188` | 25 | 65.069
H06 | `H06_long_wait@kujiale_0197` | 28 | 68.960
H06 | `H06_long_wait@kujiale_0268` | 28 | 56.248
H07 | `H07_tv_or_bus@kujiale_0153` | 15 | 64.550
H07 | `H07_tv_or_bus@kujiale_0156` | 15 | 46.139
H08 | `H08_forty_degrees@kujiale_0188` | 33 | 95.963
H08 | `H08_forty_degrees@kujiale_0200` | 33 | 67.661
H09 | `H09_cold_out_there@kujiale_0098` | 21 | 73.981
H09 | `H09_cold_out_there@kujiale_0215` | 21 | 81.676
H10 | `H10_matching_colours@kujiale_0192` | 35 | 157.802
H10 | `H10_matching_colours@kujiale_0211` | 35 | 165.057
M01 | `M01_reading_glasses@kujiale_0086` | 33 | 24.126
M01 | `M01_reading_glasses@kujiale_0211` | 33 | 28.639
M02 | `M02_cold_soup@kujiale_0077` | 24 | 54.751
M02 | `M02_cold_soup@kujiale_0106` | 24 | 36.680
M03 | `M03_three_apples@kujiale_0046` | 16 | 31.117
M03 | `M03_three_apples@kujiale_0109` | 16 | 34.013
M04 | `M04_laundry_basket@kujiale_0060` | 16 | 55.623
M04 | `M04_laundry_basket@kujiale_0176` | 16 | 92.786
M05 | `M05_spoon_for_spaghetti@kujiale_0044` | 19 | 32.183
M05 | `M05_spoon_for_spaghetti@kujiale_0198` | 19 | 25.698
M06 | `M06_cold_one@kujiale_0200` | 40 | 162.246
M06 | `M06_cold_one@kujiale_0251` | 40 | 182.819
M07 | `M07_storage_box@kujiale_0177` | 24 | 39.900
M07 | `M07_storage_box@kujiale_0223` | 24 | 49.950
M08 | `M08_smoke_alarm@kujiale_0018` | 7 | 8.181
M08 | `M08_smoke_alarm@kujiale_0038` | 7 | 5.984
M09 | `M09_dinner_plates@kujiale_0014` | 24 | 28.470
M09 | `M09_dinner_plates@kujiale_0082` | 24 | 49.572
M10 | `M10_lasagne_plastic@kujiale_0109` | 36 | 35.076
M10 | `M10_lasagne_plastic@kujiale_0196` | 36 | 36.950
M11 | `M11_eye_level@kujiale_0026` | 24 | 16.343
M11 | `M11_eye_level@kujiale_0101` | 24 | 22.173
M12 | `M12_two_baskets@kujiale_0055` | 55 | 67.426
M12 | `M12_two_baskets@kujiale_0198` | 55 | 63.396
M13 | `M13_cold_coffee@kujiale_0056` | 24 | 50.059
M13 | `M13_cold_coffee@kujiale_0058` | 28 | 59.457
M14 | `M14_blue_mug@kujiale_0056` | 15 | 23.819
M14 | `M14_blue_mug@kujiale_0072` | 15 | 31.388
M15 | `M15_bleach_vinegar@kujiale_0018` | 21 | 42.209
M15 | `M15_bleach_vinegar@kujiale_0060` | 21 | 42.140
