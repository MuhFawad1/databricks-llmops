# Closing an account

Harbor Bank is a fictional bank used for this reference implementation.

## Requirements

An account can be closed when its balance is zero or positive, no disputes are open, and no payments are pending. Joint accounts need consent from every account holder.

## Process

The customer requests closure in the app or in a branch. Any remaining balance is sent to an external account the customer names. Closure completes within 10 business days, and the customer receives a final statement.
