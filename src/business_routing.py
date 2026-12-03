
# Map customer intents to support categories
intent_to_category = {
    "cancel_order": "ORDER",
    "change_order": "ORDER",
    "change_shipping_address": "SHIPPING",
    "check_cancellation_fee": "CANCEL",
    "check_invoice": "INVOICE",
    "check_payment_methods": "PAYMENT",
    "check_refund_policy": "REFUND",
    "complaint": "FEEDBACK",
    "contact_customer_service": "CONTACT",
    "contact_human_agent": "CONTACT",
    "create_account": "ACCOUNT",
    "delete_account": "ACCOUNT",
    "delivery_options": "DELIVERY",
    "delivery_period": "DELIVERY",
    "edit_account": "ACCOUNT",
    "get_invoice": "INVOICE",
    "get_refund": "REFUND",
    "newsletter_subscription": "SUBSCRIPTION",
    "payment_issue": "PAYMENT",
    "place_order": "ORDER",
    "recover_password": "ACCOUNT",
    "registration_problems": "ACCOUNT",
    "review": "FEEDBACK",
    "set_up_shipping_address": "SHIPPING",
    "switch_account": "ACCOUNT",
    "track_order": "ORDER",
    "track_refund": "REFUND"
}


# Map categories to support departments
category_to_department = {
    "ORDER": "Order Management",
    "SHIPPING": "Shipping Support",
    "CANCEL": "Cancellation Support",
    "INVOICE": "Billing Support",
    "PAYMENT": "Payment Support",
    "REFUND": "Refund Support",
    "FEEDBACK": "Customer Relations",
    "CONTACT": "Customer Service",
    "ACCOUNT": "Account Support",
    "DELIVERY": "Delivery Support",
    "SUBSCRIPTION": "Subscription Support"
}


# Function to get routing details
def get_routing_details(intent):

    category = intent_to_category.get(intent, "UNKNOWN")

    department = category_to_department.get(
        category,
        "General Support"
    )

    return category, department



# Priority rules for customer support tickets
high_priority = [
    "complaint",
    "payment_issue",
    "cancel_order",
    "check_cancellation_fee"
]

medium_priority = [
    "change_order",
    "change_shipping_address",
    "get_refund",
    "track_refund",
    "delivery_options",
    "delivery_period",
    "track_order",
    "check_refund_policy"
]


# Function to recommend ticket priority
def get_priority(intent):

    if intent in high_priority:
        return "High"

    elif intent in medium_priority:
        return "Medium"

    else:
        return "Low"
