vload m8, 64(x0)
    delay 34
    vload m9, 72(x0)
    delay 34
    vload m10, 80(x0)
    delay 34
    vload m11, 88(x0)
    delay 34
    vmatpush.weight.mxu0 w0, m8
    delay 37
    vmatpush.weight.mxu0 w1, m9
    delay 37
    vmatmul.mxu0 acc0, m10, w0
    delay 99
    vmatmul.mxu0 acc1, m11, w1