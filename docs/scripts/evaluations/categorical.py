from railtracks import evaluations as evals

helpfulness = evals.metrics.Categorical(
    name="Helpfulness",
    description="How well does the reply answer a request to reschedule a booking?",
    categories=["Not helpful", "Somewhat helpful", "Very helpful"],
    shots=[
        ("Not helpful", "Thanks for getting in touch."),
        ("Somewhat helpful", "You can change your booking online."),
        (
            "Very helpful",
            "Open My Trips, select your booking, then choose Change date.",
        ),
    ],
)
