#!/usr/bin/env python3
"""Detect the ConnectX-7 RoCE fabric layout for NemoChonk Flash TP=2/TP=4.

Reads ranked `node_inventory` output on stdin and prints a shell-friendly plan:

  topo mesh|ring|unsupported
  rails N                                         (ring only)
  ring <rank> <cw> <ccw> <cw_devs> <ccw_devs>     (ring only; comma-separated HCA devices)
  rank <rank> <default_iface> <hcas> <gid>        (mesh only)
  peer <worker_rank> <ip>                         (mesh only; rank 0 -> worker CX7 address)
  missing <a> <b>                                 (unsupported only)

Topology rules:
  * mesh: every rank pair shares at least one IPv4 RoCE subnet.
  * ring: TP=4 and the shared-subnet graph is a single 4-node cycle. Each adjacency
    may have one or two RoCE links (rails), ordered consistently by subnet on both
    endpoints. Extra links beyond two are ignored.
"""

import argparse
import ipaddress
import sys


def parse_inventory(lines, ranks):
    nodes = {r: [] for r in ranks}
    default = {}
    for raw in lines:
        fields = raw.split()
        if not fields or not fields[0].isdigit():
            continue
        rank = int(fields[0])
        if rank not in nodes:
            continue
        rest = fields[1:]
        if not rest:
            continue
        if rest[0] == "default" and len(rest) >= 2:
            default[rank] = rest[1]
            continue
        if len(rest) != 4:
            continue
        dev, hca, cidr, gid = rest
        try:
            iface = ipaddress.ip_interface(cidr)
        except ValueError:
            continue
        if iface.version != 4:
            continue
        nodes[rank].append((dev, hca, iface, None if gid == "-" else gid))
    return nodes, default


def pair_links(nodes, a, b):
    """Return matched links sorted by subnet: [(network, entry_on_a, entry_on_b)]."""
    by_net_a = {}
    for entry in nodes.get(a, []):
        by_net_a.setdefault(entry[2].network, []).append(entry)
    by_net_b = {}
    for entry in nodes.get(b, []):
        by_net_b.setdefault(entry[2].network, []).append(entry)

    links = []
    for network in set(by_net_a) & set(by_net_b):
        left = sorted(by_net_a[network], key=lambda e: (e[0], str(e[2].ip)))[0]
        right = sorted(by_net_b[network], key=lambda e: (e[0], str(e[2].ip)))[0]
        links.append((network, left, right))
    links.sort(key=lambda item: (int(item[0].network_address), item[0].prefixlen))
    return links


def build_edge_map(nodes, ranks):
    edge_map = {}
    for i, a in enumerate(ranks):
        for b in ranks[i + 1:]:
            links = pair_links(nodes, a, b)
            if links:
                edge_map[(a, b)] = links
    return edge_map


def find_ring(ranks, edge_map):
    """Return (cycle_order, rails) for a single 4-node cycle, else None."""
    if len(ranks) != 4:
        return None
    adj = {r: set() for r in ranks}
    for a, b in edge_map:
        adj[a].add(b)
        adj[b].add(a)
    if any(len(adj[r]) != 2 for r in ranks):
        return None

    seen = set()
    stack = [ranks[0]]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(adj[cur] - seen)
    if seen != set(ranks):
        return None

    order = [0]
    prev, cur = 0, min(adj[0])
    while cur != 0:
        order.append(cur)
        nxt = [x for x in sorted(adj[cur]) if x != prev]
        if len(nxt) != 1:
            return None
        prev, cur = cur, nxt[0]
        if len(order) > 4:
            return None
    if len(order) != 4:
        return None

    edge_lens = []
    for i in range(4):
        a, b = order[i], order[(i + 1) % 4]
        edge_lens.append(len(edge_map[(min(a, b), max(a, b))]))
    rails = min(2, min(edge_lens))
    if rails < 1:
        return None
    return order, rails


def emit_mesh(nodes, default, ranks, edge_map):
    print("topo mesh")
    for r in ranks:
        used = set()
        for (a, b), links in edge_map.items():
            if r != a and r != b:
                continue
            for _, left, right in links:
                used.add(id(left if r == a else right))
        hcas, gids = [], set()
        for entry in nodes.get(r, []):
            if id(entry) in used:
                if entry[1] not in hcas:
                    hcas.append(entry[1])
                if entry[3]:
                    gids.add(entry[3])
        gid = next(iter(gids)) if len(gids) == 1 else "-"
        print("rank", r, default.get(r, "-"), ",".join(hcas) or "-", gid)

    for other in ranks:
        if other == 0:
            continue
        links = edge_map.get((0, other), [])
        if links:
            ips = [right[2].ip for _, _, right in links]
            print("peer", other, min(ips))


def emit_ring(ranks, edge_map):
    found = find_ring(ranks, edge_map)
    if not found:
        return False
    order, rails = found
    rows = []
    for i, r in enumerate(order):
        cw = order[(i + 1) % 4]
        ccw = order[(i - 1) % 4]
        cw_key = (min(r, cw), max(r, cw))
        ccw_key = (min(r, ccw), max(r, ccw))
        cw_links = edge_map[cw_key][:rails]
        ccw_links = edge_map[ccw_key][:rails]
        cw_devs = [left[1] if r == cw_key[0] else right[1] for _, left, right in cw_links]
        ccw_devs = [left[1] if r == ccw_key[0] else right[1] for _, left, right in ccw_links]
        if len(set(cw_devs)) != len(cw_devs) or len(set(ccw_devs)) != len(ccw_devs):
            return False
        rows.append((r, cw, ccw, ",".join(cw_devs), ",".join(ccw_devs)))

    print("topo ring")
    print("rails", rails)
    for row in rows:
        print("ring", *row)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", nargs="+", type=int, required=True)
    parser.add_argument("--want", choices=("auto", "mesh", "ring"), default="auto")
    args = parser.parse_args()
    ranks = args.ranks
    nodes, default = parse_inventory(sys.stdin, ranks)
    edge_map = build_edge_map(nodes, ranks)

    mesh_ok = all(
        edge_map.get((min(a, b), max(a, b)))
        for i, a in enumerate(ranks)
        for b in ranks[i + 1:]
    )
    ring_ok = find_ring(ranks, edge_map) is not None

    if args.want == "mesh":
        chosen = "mesh" if mesh_ok else "unsupported"
    elif args.want == "ring":
        chosen = "ring" if ring_ok else "unsupported"
    else:
        chosen = "mesh" if mesh_ok else ("ring" if ring_ok else "unsupported")

    if chosen == "mesh":
        emit_mesh(nodes, default, ranks, edge_map)
        return 0
    if chosen == "ring" and emit_ring(ranks, edge_map):
        return 0

    print("topo unsupported")
    for i, a in enumerate(ranks):
        for b in ranks[i + 1:]:
            if not edge_map.get((min(a, b), max(a, b))):
                print("missing", a, b)
    return 0


if __name__ == "__main__":
    sys.exit(main())
