def final_price(price, is_member):
    discount = 0
    if is_member and price > 500:
        discount = 50
    return price + discount
