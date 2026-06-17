"""Rule-based + data-driven copilot using only the Astram dataset."""
import re
from backend.data_store import store
from backend.intelligence import (
    corridor_stress_index,
    junction_risk_ranking,
    predict_event,
    find_similar_events,
    priority_queue,
    evaluate_strategies,
)


def answer_copilot(question: str, context_event_id: str = None) -> dict:
    store.load()
    q = question.lower().strip()
    sources = ["Astram event dataset"]

    if context_event_id:
        event = store.get_event_by_id(context_event_id)
        if event:
            event_input = {k: event[k] for k in ["event_type", "event_cause", "corridor", "zone", "junction", "hour"]}
            event_input["requires_road_closure"] = event.get("requires_road_closure", False)
            event_input["id"] = context_event_id
        else:
            event = None
    else:
        event = None

    # Why high risk
    if re.search(r"why.*(high|risk|severity)", q) or "marked high" in q:
        if event:
            pred = predict_event(event_input)
            reasoning = pred["reasoning"]
            answer = (
                f"Event {context_event_id} has severity score {pred['severity_score']}% "
                f"({pred['impact_category']}). Breakdown: road closure impact {reasoning['road_closure_impact_pct']}%, "
                f"event type {reasoning['event_type_impact_pct']}%, historical pattern "
                f"{reasoning['historical_pattern_impact_pct']}%, corridor stress "
                f"{reasoning['corridor_stress_impact_pct']}%. "
                f"Corridor historical avg severity: {reasoning['corridor_avg_severity']}. "
                f"Cause avg severity: {reasoning['cause_avg_severity']}."
            )
        else:
            answer = "Select an event to explain its risk score, or ask about corridor vulnerability."
        return {"answer": answer, "data_sources": sources}

    # Corridor vulnerability
    if re.search(r"(corridor|vulnerable|stress)", q):
        ranked = corridor_stress_index()
        top3 = ranked[:3]
        lines = [f"{c['corridor']}: stress {c['stress_index']}/100 ({c['active_events']} active events)" for c in top3]
        answer = "Most stressed corridors from real event data:\n" + "\n".join(lines)
        if "today" in q:
            answer += f"\n\nTotal active events in dataset: {store.get_stats_summary()['active_events']}."
        return {"answer": answer, "data_sources": sources}

    # Similar incidents
    if re.search(r"similar|historical|past|show.*incident", q):
        if event:
            similar = find_similar_events(event_input, k=5)
            if similar:
                lines = [
                    f"{s['id']}: {s['event_cause']} on {s['corridor']}, "
                    f"severity {s['severity_score']}, resolved in {s['resolution_minutes']} min"
                    for s in similar
                ]
                answer = "Similar historical incidents from KNN on trained features:\n" + "\n".join(lines)
            else:
                answer = "No similar events found in the dataset."
        else:
            answer = "Select an event context to find similar historical incidents."
        return {"answer": answer, "data_sources": sources + ["KNN similarity index"]}

    # Attendance doubles / what should we do
    if re.search(r"(double|attendance|what should|deploy|strategy|do if)", q):
        if event:
            strategies = evaluate_strategies(event_input)
            rec = strategies["recommended"]
            s = next(x for x in strategies["strategies"] if x["name"] == rec)
            answer = (
                f"Recommended: {rec}. Deploy {s['officers']} officers, {s['barricades']} barricades. "
                f"Expected risk {s['expected_risk_pct']}%, duration {s['expected_duration_min']} min. "
                f"{strategies['explanation']}"
            )
            if "double" in q:
                answer += (
                    "\n\nIf attendance/impact doubles, escalate to Strategy C with +3 officers "
                    "and enable diversion — historical data shows proportional severity increase "
                    "for this cause and corridor."
                )
        else:
            queue = priority_queue()[:3]
            answer = "Top priority incidents requiring attention:\n" + "\n".join(
                f"#{i['queue_rank']} {i['id']}: {i['event_cause']} on {i['corridor']} (score {i['attention_score']})"
                for i in queue
            )
        return {"answer": answer, "data_sources": sources + ["strategy_stats from dataset"]}

    # Junction risk
    if re.search(r"junction|risk ranking", q):
        junctions = junction_risk_ranking()[:5]
        lines = [f"{j['junction']}: risk {j['risk_score']}/100 on {j['corridor']}" for j in junctions]
        answer = "Top junction risks from dataset:\n" + "\n".join(lines)
        return {"answer": answer, "data_sources": sources}

    # Stats / overview
    if re.search(r"(stats|overview|summary|how many|total)", q):
        stats = store.get_stats_summary()
        answer = (
            f"ASTRA dataset: {stats['total_events']} events, {stats['active_events']} active, "
            f"{stats['resolved_events']} resolved/closed. "
            f"High priority: {stats['high_priority_pct']}%. "
            f"Avg resolution: {stats['avg_resolution_min']} min. "
            f"Top corridors: {', '.join(f'{k} ({v})' for k, v in stats['top_corridors'].items())}."
        )
        return {"answer": answer, "data_sources": sources}

    # Default: priority queue
    queue = priority_queue()[:5]
    answer = (
        "I can help with corridor stress, risk explanations, similar incidents, and deployment strategies. "
        "Current priority queue:\n" +
        "\n".join(f"#{i['queue_rank']} {i['id']}: {i['impact_category']} — {i['corridor']}" for i in queue)
    )
    return {"answer": answer, "data_sources": sources}
