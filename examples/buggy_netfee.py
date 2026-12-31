def net_fee(price, qty, discount):
    subtotal = price * qty
    tax = subtotal // 5
    gross = subtotal + tax
    saving = discount + qty
    after = saving - gross
    if after > 40:
        return after
    return after + tax
