from buggy_netfee import net_fee

assert net_fee(10, 3, 5) == 29
assert net_fee(20, 1, 0) == 24
assert net_fee(5, 4, 3) == 18
assert net_fee(50, 2, 10) == 128
assert net_fee(1, 1, 0) == 1
assert net_fee(30, 2, 7) == 75
assert net_fee(7, 5, 11) == 27
assert net_fee(3, 9, 4) == 20
assert net_fee(100, 1, 0) == 139
assert net_fee(2, 2, 9) == -6
