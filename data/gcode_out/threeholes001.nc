(threeholes001 [optimized order])
(units mm; work zero: X0 Y0 = stock corner [min X, min Y], Z0 = top of stock)
(stock size X180.00 Y120.00 Z30.00)
(drilling is written as plain G0/G1 moves with pecking [no canned cycles])
G21 G90 G17 G54 G40 G49 G80 G94
G0 Z20.000
M5
T1 M6
S8100 M3
(feature 1 - Blind hole: spot drill)
G0 X69.600 Y79.500
G0 Z2.000
G1 Z-1.000 F567
G0 Z2.000
(feature 3 - Blind hole: spot drill)
(REVIEW BEFORE CUTTING: low AI confidence 0.00)
G0 X124.088 Y72.470
G1 Z-1.000 F567
G0 Z2.000
(feature 2 - Blind hole: spot drill)
(REVIEW BEFORE CUTTING: low AI confidence 0.00, face pattern is unusual for this feature type)
G0 X126.600 Y68.765
G1 Z-1.000 F567
G0 Z2.000
(feature 4 - Blind hole: spot drill)
(REVIEW BEFORE CUTTING: low AI confidence 0.00)
G0 X130.300 Y63.496
G1 Z-1.000 F567
G0 Z2.000
G0 Z20.000
M5
T5 M6
S5500 M3
(feature 3 - Blind hole: drill D6.00 depth 10.00)
(REVIEW BEFORE CUTTING: low AI confidence 0.00)
G0 X124.088 Y72.470
G0 Z2.000
G1 Z-6.000 F918
G0 Z2.000
G0 Z-5.500
G1 Z-10.000 F918
G0 Z2.000
G0 Z20.000
M5
T6 M6
S4120 M3
(feature 2 - Blind hole: drill D8.00 depth 10.00)
(REVIEW BEFORE CUTTING: low AI confidence 0.00, face pattern is unusual for this feature type)
G0 X126.600 Y68.765
G0 Z2.000
G1 Z-8.000 F870
G0 Z2.000
G0 Z-7.500
G1 Z-10.000 F870
G0 Z2.000
G0 Z20.000
M5
T7 M6
S3300 M3
(feature 4 - Blind hole: drill D10.00 depth 10.00)
(REVIEW BEFORE CUTTING: low AI confidence 0.00)
G0 X130.300 Y63.496
G0 Z2.000
G1 Z-10.000 F828
G0 Z2.000
(feature 1 - Blind hole: drill D10.00 depth 10.00)
G0 X69.600 Y79.500
G1 Z-10.000 F828
G0 Z2.000
G0 Z20.000
M5
T13 M6
S6470 M3
(feature 0 - Rectangular pocket: pocket 40.0 x 30.0 depth 4.0, end mill D12)
G0 Z5.000
G0 X73.600 Y9.400
G0 Z2.000
G0 X79.900 Y15.700
G0 Z0.500
G1 Z-2.400 F443
G1 X107.300 F1476
G1 Y21.700 F1476
G1 X79.900 F1476
G1 Y27.700 F1476
G1 X107.300 F1476
G1 Y33.100 F1476
G1 X79.900 F1476
G0 Z2.000
G0 X79.900 Y15.700
G0 Z-1.900
G1 Z-4.000 F443
G1 X107.300 F1476
G1 Y21.700 F1476
G1 X79.900 F1476
G1 Y27.700 F1476
G1 X107.300 F1476
G1 Y33.100 F1476
G1 X79.900 F1476
G0 Z2.000
(finishing pass along the walls at full depth)
G0 X79.900 Y15.700
G0 Z-3.500
G1 Z-4.000 F443
G1 X79.600 Y15.400 F1476
G1 X107.600 Y15.400 F1476
G1 X107.600 Y33.400 F1476
G1 X79.600 Y33.400 F1476
G1 X79.600 Y15.400 F1476
G1 X79.900 Y15.700 F1476
G0 Z5.000
M5
G0 Z20.000
G0 X0.000 Y0.000
M30
