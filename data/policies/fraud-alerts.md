# Fraud alerts

Harbor Bank is a fictional bank used for this reference implementation.

## How alerts work

When a card payment looks unusual, the bank declines it and sends a push notification and a text message asking the customer to confirm or reject the payment. The bank never asks for a PIN, a full card number or a one-time passcode in an alert.

## Confirming or rejecting

If the customer confirms the payment, they can retry it immediately. If they reject it, the card is frozen and a replacement is sent automatically.

## Scam warning

Anyone who calls claiming to be from the bank and asks for a one-time passcode is a scammer. The customer should hang up and call the number on the back of the card.
