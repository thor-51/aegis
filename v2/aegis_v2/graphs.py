"""Fixed call graphs of two public microservice benchmarks (for the topology-sensitivity study).

Edge (A, B) means "A calls B". The graphs were written down from the projects' public architecture diagrams
(GoogleCloudPlatform/microservices-demo "Online Boutique", microservices-demo/microservices-demo "Sock Shop").
Check them against the diagrams before you cite them: databases and caches are modelled as services too.
"""
import networkx as nx

ONLINE_BOUTIQUE = {
    "frontend": ["adservice", "cartservice", "checkoutservice", "currencyservice", "productcatalogservice",
                 "recommendationservice", "shippingservice"],
    "checkoutservice": ["cartservice", "currencyservice", "emailservice", "paymentservice", "productcatalogservice", "shippingservice"],
    "recommendationservice": ["productcatalogservice"],
    "cartservice": ["redis-cart"],
    "adservice": [], "currencyservice": [], "emailservice": [], "paymentservice": [], "productcatalogservice": [],
    "shippingservice": [], "redis-cart": [],
}
SOCK_SHOP = {
    "front-end": ["catalogue", "carts", "orders", "user"],
    "orders": ["carts", "user", "payment", "shipping", "orders-db"],
    "carts": ["carts-db"], "catalogue": ["catalogue-db"], "user": ["user-db"],
    "shipping": ["rabbitmq"], "queue-master": ["rabbitmq"],
    "payment": [], "orders-db": [], "carts-db": [], "catalogue-db": [], "user-db": [], "rabbitmq": [],
}
GRAPHS = {"online_boutique": ONLINE_BOUTIQUE, "sock_shop": SOCK_SHOP}


def get_graph(name):
    """Returns (n_services, DiGraph with integer node labels 0..n-1)."""
    d = GRAPHS[name]; names = sorted(set(d) | {c for v in d.values() for c in v}); idx = {s: i for i, s in enumerate(names)}
    g = nx.DiGraph(); g.add_nodes_from(range(len(names)))
    for a, cs in d.items():
        for c in cs: g.add_edge(idx[a], idx[c])
    assert nx.is_directed_acyclic_graph(g)
    return len(names), g
