from app.scheduler import ScheduledRequest, SchedulingPolicy, SmartScheduler


def test_fifo_scheduler_preserves_arrival_order() -> None:
    requests = [
        ScheduledRequest(prompt="first", max_tokens=8, priority=9, created_at=1.0),
        ScheduledRequest(prompt="second", max_tokens=8, priority=1, created_at=2.0),
        ScheduledRequest(prompt="third", max_tokens=8, priority=0, created_at=3.0),
    ]
    scheduler = SmartScheduler(policy=SchedulingPolicy.FIFO, max_batch_size=2)
    batch = scheduler.plan_batch_now(requests)
    assert [r.prompt for r in batch] == ["first", "second"]


def test_priority_scheduler_orders_by_priority_then_arrival() -> None:
    requests = [
        ScheduledRequest(prompt="low", max_tokens=8, priority=9, created_at=1.0),
        ScheduledRequest(prompt="urgent-new", max_tokens=8, priority=1, created_at=3.0),
        ScheduledRequest(prompt="urgent-old", max_tokens=8, priority=1, created_at=2.0),
    ]
    scheduler = SmartScheduler(policy=SchedulingPolicy.PRIORITY, max_batch_size=3)
    batch = scheduler.plan_batch_now(requests)
    assert [r.prompt for r in batch] == ["urgent-old", "urgent-new", "low"]


def test_scheduler_respects_max_batch_size() -> None:
    requests = [
        ScheduledRequest(prompt=str(i), max_tokens=8, priority=i, created_at=float(i))
        for i in range(5)
    ]
    scheduler = SmartScheduler(policy=SchedulingPolicy.PRIORITY, max_batch_size=2)
    assert len(scheduler.plan_batch_now(requests)) == 2
