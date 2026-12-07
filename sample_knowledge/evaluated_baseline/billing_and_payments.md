# Billing and Payment Support Guide

**Document type:** Internal support knowledge article  
**Version:** 1.0  
**Applies to:** Synthetic Support Operations demo environment  
**Last reviewed:** 7 December 2026

## Purpose
Help support agents triage billing questions, failed payments, duplicate-charge reports, and payment-status mismatches.

## Information to collect
- Customer or account reference using approved ticket fields.
- Invoice number or order reference, if available.
- Transaction date and approximate amount.
- Currency.
- Payment method type (for example, card or bank transfer), not full payment credentials.
- What the customer expected and what happened.
- Approved transaction reference, if available.

Never request or store a full card number, CVV/CVC, PIN, online-banking password, or one-time payment code.

## Payment appears to have failed
1. Ask whether the bank or payment provider shows a completed, pending, or declined transaction.
2. Check the internal billing or payment record using the approved reference.
3. Compare payment status and timestamp with the customer's report.
4. If the internal record confirms failure, explain that the payment was not recorded as successful and direct the customer to the approved retry method.
5. If the customer sees a debit but the internal record shows no completed payment, do not advise an immediate retry. Escalate for reconciliation to avoid a possible duplicate payment.

Do not claim a payment succeeded or failed unless the payment record supports it.

## Customer reports a duplicate charge
Record both transaction dates, amounts, currencies, and available references. Check whether both entries are completed charges or one is pending/authorization-only. Compare with internal order and payment records. If both appear to be completed charges for one purchase, escalate to billing or payment reconciliation.

If one entry is pending, explain only what the provider's confirmed status supports. Do not guarantee when a pending authorization will disappear. Do not promise a refund or reversal until confirmed.

## Invoice or amount question
Ask for the invoice number and specific line item. Compare the invoice with the authoritative billing record. Explain only charges visible in that record. Escalate unexplained differences or issues requiring specialist review.

## Payment security
- Never collect full card details, CVV/CVC, PIN, passwords, or one-time codes.
- Use approved payment systems and internal references.
- Do not ask for unredacted payment screenshots.
- If sensitive credentials were shared, do not repeat them in the ticket; follow the organization's security procedure.

## Suggested customer response
Hello,

Thank you for contacting us about your payment. We can review the transaction using the invoice or transaction reference, date, amount, and currency.

Please do not send your full card number, security code, PIN, password, or one-time verification code. If your bank shows a debit but the payment is not confirmed in our billing record, we will route the case for payment reconciliation before advising you to retry.

Regards,  
Billing Support

## Escalation criteria
Escalate if the bank reports a debit but no matching completed payment exists internally, two completed charges may relate to one purchase, invoice amounts conflict with authoritative records, payment status is unclear, or sensitive payment information may have been exposed.

## Search terms
payment failed, duplicate charge, charged twice, billing issue, invoice mismatch, payment pending, transaction not found, payment reconciliation
