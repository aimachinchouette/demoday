"""Deterministic dataset families for leakage-controlled evaluation."""

from collections import Counter, defaultdict
from hashlib import sha256

from research.datasets.normalization import normalize_text


FAMILY_VERSION = "1.0.0"


class UnionFind:

    def __init__(self, identifiers):

        self.parent = {
            identifier: identifier
            for identifier in identifiers
        }

    def find(self, identifier):

        root = identifier

        while self.parent[root] != root:
            root = self.parent[root]

        while self.parent[identifier] != identifier:

            previous = self.parent[identifier]
            self.parent[identifier] = root
            identifier = previous

        return root

    def union(self, left, right):

        first = self.find(left)
        second = self.find(right)

        if first != second:

            low, high = sorted((first, second))
            self.parent[high] = low


def pair_key(pair):

    return tuple(sorted((
        pair["left_id"],
        pair["right_id"],
    )))


def family_identifier(members):

    return sha256(
        ":".join(sorted(members)).encode("utf-8")
    ).hexdigest()


def build_families(
    records,
    retained_ids,
    fuzzy_pairs,
    document_pairs,
    excerpt_pairs,
    reviews,
):

    records = list(records)
    retained_ids = set(retained_ids)

    eligible = {
        record.record_id: record
        for record in records
        if not record.quality_flags
    }

    if len({r.record_id for r in records}) != len(records):
        raise ValueError("Duplicate record identifiers.")

    if not retained_ids <= eligible.keys():
        raise ValueError("Invalid retained identifiers.")

    graph = UnionFind(eligible)

    edges = defaultdict(set)

    def connect(left, right, reason):

        if (
            left not in eligible
            or right not in eligible
            or left == right
        ):
            raise ValueError("Invalid family relationship.")

        key = tuple(sorted((left, right)))

        edges[key].add(reason)
        graph.union(left, right)

    # Comparison normalization only.
    # Original text is never modified.

    exact_groups = defaultdict(list)

    for record in eligible.values():

        key = normalize_text(record.text).casefold()

        exact_groups[key].append(record.record_id)

    for members in exact_groups.values():

        members = sorted(members)

        for member in members[1:]:
            connect(
                members[0],
                member,
                "normalized_casefold_match",
            )

    fuzzy_pairs = list(fuzzy_pairs)

    fuzzy_keys = {
        pair_key(pair)
        for pair in fuzzy_pairs
    }

    if len(fuzzy_keys) != len(fuzzy_pairs):
        raise ValueError("Duplicate fuzzy relationships.")

    review_lookup = {}

    for review in reviews:

        key = pair_key(review)

        if key not in fuzzy_keys or key in review_lookup:
            raise ValueError("Invalid review relationship.")

        decision = review["decision"]

        if decision not in {
            "redundant", "related", "unrelated", "unsure"
        }:
            raise ValueError("Invalid review decision.")

        review_lookup[key] = decision

    skipped_unrelated = 0

    for pair in fuzzy_pairs:

        left, right = pair_key(pair)

        if any(
            eligible[identifier].granularity != "sentence"
            for identifier in (left, right)
        ):
            raise ValueError("Invalid fuzzy granularity.")

        decision = review_lookup.get(
            (left, right),
            "unreviewed",
        )

        if decision == "unrelated":

            skipped_unrelated += 1
            continue

        connect(
            left,
            right,
            f"fuzzy_{decision}",
        )

    for pair in document_pairs:

        left, right = pair_key(pair)

        if any(
            eligible[identifier].granularity != "document"
            for identifier in (left, right)
        ):
            raise ValueError("Invalid document granularity.")

        connect(left, right, "document_overlap")

    for pair in excerpt_pairs:

        left = pair["left_id"]
        right = pair["right_id"]

        if (
            eligible[left].granularity != "sentence"
            or eligible[right].granularity != "document"
        ):
            raise ValueError("Invalid excerpt granularity.")

        connect(left, right, "sentence_document_overlap")

    components = defaultdict(list)

    for identifier in sorted(eligible):

        components[graph.find(identifier)].append(
            identifier
        )

    families = []
    membership = []

    for members in components.values():

        members = sorted(members)

        family_id = family_identifier(members)

        retained = [
            identifier
            for identifier in members
            if identifier in retained_ids
        ]

        granularities = {
            eligible[identifier].granularity
            for identifier in members
        }

        sources = {
            eligible[identifier].source_id
            for identifier in members
        }

        labels = defaultdict(set)

        for identifier in retained:

            record = eligible[identifier]

            labels[record.granularity].add(
                record.cefr_level
            )

        families.append({
            "family_id": family_id,
            "members": members,
            "record_count": len(members),
            "retained_count": len(retained),
            "granularities": sorted(granularities),
            "sources": sorted(sources),
            "mixed_retained_labels": any(
                len(values) > 1
                for values in labels.values()
            ),
        })

        for identifier in members:

            membership.append({
                "record_id": identifier,
                "family_id": family_id,
                "retained": identifier in retained_ids,
            })

    families.sort(
        key=lambda family: family["family_id"]
    )

    membership.sort(
        key=lambda member: member["record_id"]
    )

    relationships = [
        {
            "left_id": left,
            "right_id": right,
            "reasons": sorted(reasons),
        }
        for (left, right), reasons in sorted(edges.items())
    ]

    lookup = {
        member["record_id"]: member["family_id"]
        for member in membership
    }

    if set(lookup) != set(eligible):
        raise RuntimeError("Incomplete family membership.")

    if any(
        lookup[edge["left_id"]] != lookup[edge["right_id"]]
        for edge in relationships
    ):
        raise RuntimeError("Disconnected family relationship.")

    # Audit repeated document titles without assuming
    # that a shared title always identifies a shared story.

    titles = defaultdict(list)

    for record in eligible.values():

        if record.granularity == "document" and record.title:

            key = (
                record.source_id,
                normalize_text(record.title).casefold(),
            )

            titles[key].append(record.record_id)

    title_groups = [
        members
        for members in titles.values()
        if len(members) > 1
    ]

    report = {
        "family_version": FAMILY_VERSION,
        "input_records": len(records),
        "eligible_records": len(eligible),
        "structural_exclusions":
            len(records) - len(eligible),
        "retained_records": len(retained_ids),
        "families": len(families),
        "retained_families": sum(
            f["retained_count"] > 0
            for f in families
        ),
        "singleton_families": sum(
            f["record_count"] == 1
            for f in families
        ),
        "multi_record_families": sum(
            f["record_count"] > 1
            for f in families
        ),
        "cross_source_families": sum(
            len(f["sources"]) > 1
            for f in families
        ),
        "cross_granularity_families": sum(
            len(f["granularities"]) > 1
            for f in families
        ),
        "mixed_retained_label_families": sum(
            f["mixed_retained_labels"]
            for f in families
        ),
        "largest_family": max(
            (f["record_count"] for f in families),
            default=0,
        ),
        "largest_retained_family": max(
            (f["retained_count"] for f in families),
            default=0,
        ),
        "relationship_edges": len(relationships),
        "reviewed_unrelated_edges_skipped":
            skipped_unrelated,
        "relationship_reasons": dict(sorted(Counter(
            reason
            for edge in relationships
            for reason in edge["reasons"]
        ).items())),
        "family_size_distribution": dict(sorted(
            Counter(
                str(f["record_count"])
                for f in families
            ).items(),
            key=lambda item: int(item[0]),
        )),
        "repeated_document_title_groups":
            len(title_groups),
        "title_groups_spanning_families": sum(
            len({lookup[i] for i in members}) > 1
            for members in title_groups
        ),
        "additional_records_removed": 0,
    }

    return families, membership, relationships, report
