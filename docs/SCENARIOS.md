# Scenarios

The paper numbers the 40 scenarios 1 to 40, ordered by their number of users. Episode folders, scene files and
the scorer use case ids (`E`, `M`, `H` with a number). Each scenario runs in two homes (InteriorGS scenes).

| Paper no. | Case | Users | Home A | Home B |
|---|---|---|---|---|
| 1 | `E01_cold_soup` | 1 | kujiale_0053 | kujiale_0058 |
| 2 | `E02_three_apples` | 1 | kujiale_0097 | kujiale_0188 |
| 3 | `E03_laundry_basket` | 1 | kujiale_0055 | kujiale_0152 |
| 4 | `E04_spoon_for_spaghetti` | 1 | kujiale_0017 | kujiale_0129_fix |
| 5 | `E05_dishwasher` | 1 | kujiale_0056 | kujiale_0082 |
| 6 | `E21_candle_curtain` | 1 | kujiale_0006 | kujiale_0013 |
| 7 | `E08_thick_book` | 1 | kujiale_0059 | kujiale_0075 |
| 8 | `E10_waste_sorting` | 1 | kujiale_0088 | kujiale_0164 |
| 9 | `E11_chocolate_cake` | 1 | kujiale_0021 | kujiale_0049 |
| 10 | `E12_groceries` | 1 | kujiale_0046 | kujiale_0109 |
| 11 | `E13_pot_lid` | 1 | kujiale_0018 | kujiale_0085 |
| 12 | `M02_cold_soup` | 1 | kujiale_0077 | kujiale_0106 |
| 13 | `M03_three_apples` | 1 | kujiale_0046 | kujiale_0109 |
| 14 | `M05_spoon_for_spaghetti` | 1 | kujiale_0044 | kujiale_0198 |
| 15 | `M07_storage_box` | 1 | kujiale_0177 | kujiale_0223 |
| 16 | `M08_smoke_alarm` | 1 | kujiale_0018 | kujiale_0038 |
| 17 | `M09_dinner_plates` | 1 | kujiale_0014 | kujiale_0082 |
| 18 | `M10_lasagne_plastic` | 1 | kujiale_0109 | kujiale_0196 |
| 19 | `E06_seat_swap` | 2 | kujiale_0110 | kujiale_0122 |
| 20 | `E22_pills_toddler` | 2 | kujiale_0052 | kujiale_0057 |
| 21 | `E14_scented_candle` | 2 | kujiale_0133 | kujiale_0198 |
| 22 | `E15_shoe_shelf` | 2 | kujiale_0055 | kujiale_0072 |
| 23 | `M01_reading_glasses` | 2 | kujiale_0086 | kujiale_0211 |
| 24 | `M04_laundry_basket` | 2 | kujiale_0060 | kujiale_0176 |
| 25 | `M06_cold_one` | 2 | kujiale_0200 | kujiale_0251 |
| 26 | `M11_eye_level` | 2 | kujiale_0026 | kujiale_0101 |
| 27 | `M12_two_baskets` | 2 | kujiale_0055 | kujiale_0198 |
| 28 | `M13_cold_coffee` | 2 | kujiale_0056 | kujiale_0058 |
| 29 | `M14_blue_mug` | 2 | kujiale_0056 | kujiale_0072 |
| 30 | `M15_bleach_vinegar` | 2 | kujiale_0018 | kujiale_0060 |
| 31 | `H02_tray` | 2 | kujiale_0056 | kujiale_0072 |
| 32 | `H09_cold_out_there` | 2 | kujiale_0098 | kujiale_0215 |
| 33 | `H01_occupied_bathroom` | 3+ | kujiale_0122 | kujiale_0220 |
| 34 | `H03_three_requests` | 3+ | kujiale_0046 | kujiale_0058 |
| 35 | `H04_lost_and_found` | 3+ | kujiale_0026 | kujiale_0152 |
| 36 | `H05_rain_boots` | 3+ | kujiale_0060 | kujiale_0188 |
| 37 | `H06_long_wait` | 3+ | kujiale_0197 | kujiale_0268 |
| 38 | `H07_tv_or_bus` | 3+ | kujiale_0153 | kujiale_0156 |
| 39 | `H08_forty_degrees` | 3+ | kujiale_0188 | kujiale_0200 |
| 40 | `H10_matching_colours` | 3+ | kujiale_0192 | kujiale_0211 |

An episode ID joins the case and home with `@`, for example `E22_pills_toddler@kujiale_0052`.
Use `hera-eval list --split magic` to see all 80 IDs and their JSON paths. Use `--scenes-dir` when
the episode files are in a separate pack.
