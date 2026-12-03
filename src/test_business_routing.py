
from business_routing import get_routing_details, get_priority

test_intents = [
    "track_order",
    "payment_issue",
    "get_refund",
    "recover_password",
    "complaint"
]

for intent in test_intents:

    category, department = get_routing_details(intent)
    priority = get_priority(intent)

    print("\nIntent:", intent)
    print("Category:", category)
    print("Department:", department)
    print("Priority:", priority)

