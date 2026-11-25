(twoholes_same001 [naive order])
(units mm; work zero: X0 Y0 = stock corner [min X, min Y], Z0 = top of stock)
(stock size X180.00 Y90.00 Z25.00)
(drilling is written as plain G0/G1 moves with pecking [no canned cycles])
G21 G90 G17 G54 G40 G49 G80 G94
G0 Z20.000
M5
T1 M6
S8100 M3
(feature 0 - Blind hole: spot drill)
G0 X64.900 Y13.800
G0 Z2.000
G1 Z-1.000 F567
G0 Z2.000
G0 Z20.000
M5
T5 M6
S5500 M3
(feature 0 - Blind hole: drill D6.00 depth 15.00)
G0 Z2.000
G1 Z-6.000 F918
G0 Z2.000
G0 Z-5.500
G1 Z-12.000 F918
G0 Z2.000
G0 Z-11.500
G1 Z-15.000 F918
G0 Z2.000
G0 Z20.000
M5
T1 M6
S8100 M3
(feature 1 - Blind hole: spot drill)
G0 X30.300 Y44.100
G0 Z2.000
G1 Z-1.000 F567
G0 Z2.000
G0 Z20.000
M5
T7 M6
S3300 M3
(feature 1 - Blind hole: drill D10.00 depth 12.00)
G0 Z2.000
G1 Z-10.000 F828
G0 Z2.000
G0 Z-9.500
G1 Z-12.000 F828
G0 Z2.000
G0 Z20.000
M5
T1 M6
S8100 M3
(feature 2 - Blind hole: spot drill)
(REVIEW BEFORE CUTTING: low AI confidence 0.25)
G0 X125.800 Y53.800
G0 Z2.000
G1 Z-1.000 F567
G0 Z2.000
G0 Z20.000
M5
T8 M6
S2750 M3
(feature 2 - Blind hole: drill D12.00 depth 10.00)
(REVIEW BEFORE CUTTING: low AI confidence 0.25)
G0 Z2.000
G1 Z-10.000 F800
G0 Z2.000
G0 Z20.000
M5
T1 M6
S8100 M3
(feature 3 - Blind hole: spot drill)
(REVIEW BEFORE CUTTING: low AI confidence 0.26)
G0 X118.797 Y48.400
G0 Z2.000
G1 Z-1.000 F567
G0 Z2.000
G0 Z20.000
M5
T7 M6
S3300 M3
(feature 3 - Blind hole: drill D10.00 depth 10.00)
(REVIEW BEFORE CUTTING: low AI confidence 0.26)
G0 Z2.000
G1 Z-10.000 F828
G0 Z2.000
M5
G0 Z20.000
G0 X0.000 Y0.000
M30
