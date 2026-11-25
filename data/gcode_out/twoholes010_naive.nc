(twoholes010 [naive order])
(units mm; work zero: X0 Y0 = stock corner [min X, min Y], Z0 = top of stock)
(stock size X180.00 Y100.00 Z20.00)
(drilling is written as plain G0/G1 moves with pecking [no canned cycles])
G21 G90 G17 G54 G40 G49 G80 G94
G0 Z20.000
M5
T1 M6
S8100 M3
(feature 0 - Blind hole: spot drill)
G0 X27.400 Y42.200
G0 Z2.000
G1 Z-1.000 F567
G0 Z2.000
G0 Z20.000
M5
T5 M6
S5500 M3
(feature 0 - Blind hole: drill D6.00 depth 12.00)
G0 Z2.000
G1 Z-6.000 F918
G0 Z2.000
G0 Z-5.500
G1 Z-12.000 F918
G0 Z2.000
G0 Z20.000
M5
T1 M6
S8100 M3
(feature 1 - Blind hole: spot drill)
G0 X14.100 Y64.900
G0 Z2.000
G1 Z-1.000 F567
G0 Z2.000
G0 Z20.000
M5
T5 M6
S5500 M3
(feature 1 - Blind hole: drill D6.00 depth 8.00)
G0 Z2.000
G1 Z-6.000 F918
G0 Z2.000
G0 Z-5.500
G1 Z-8.000 F918
G0 Z2.000
G0 Z20.000
M5
T1 M6
S8100 M3
(feature 2 - Blind hole: spot drill)
(REVIEW BEFORE CUTTING: low AI confidence 0.87)
G0 X91.469 Y64.400
G0 Z2.000
G1 Z-1.000 F567
G0 Z2.000
G0 Z20.000
M5
T5 M6
S5500 M3
(feature 2 - Blind hole: drill D6.00 depth 12.00)
(REVIEW BEFORE CUTTING: low AI confidence 0.87)
G0 Z2.000
G1 Z-6.000 F918
G0 Z2.000
G0 Z-5.500
G1 Z-12.000 F918
G0 Z2.000
G0 Z20.000
M5
T1 M6
S8100 M3
(feature 3 - Blind hole: spot drill)
(REVIEW BEFORE CUTTING: low AI confidence 0.87)
G0 X85.658 Y63.400
G0 Z2.000
G1 Z-1.000 F567
G0 Z2.000
G0 Z20.000
M5
T6 M6
S4120 M3
(feature 3 - Blind hole: drill D8.00 depth 12.00)
(REVIEW BEFORE CUTTING: low AI confidence 0.87)
G0 Z2.000
G1 Z-8.000 F870
G0 Z2.000
G0 Z-7.500
G1 Z-12.000 F870
G0 Z2.000
M5
G0 Z20.000
G0 X0.000 Y0.000
M30
