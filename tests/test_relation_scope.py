"""Routing tests. For an exported Pipe, pass its module as DISPATCH_MODULE."""

import unittest

from page_evidence import guard_relationship

# No title field and no identifying text in the filename.
PAGE = dict(
    deck="Notes.pdf",
    slide=7,
    page=4,
    revision="b",
    text="Notes | Beta Unit Gamma Delta In |",
    connections=dict(
        page=4,
        revision="b",
        nodes=[
            dict(id=1, label="Beta Unit"),
            dict(id=2, label="Gamma"),
            dict(id=3, label="Delta"),
            dict(id=4, label="In"),
        ],
        paths=[dict(a=1, b=2), dict(a=1, b=4)],
    ),
)

ORDINARY = (
    "How many users are connected to Dropbox?",
    "How many clients are connected to our sandbox?",
    "How many lines does the chart have?",
    "What day does Beta Unit send invoices?",
    "What percentage of tickets does Beta Unit send to Gamma?",
    "When will Gamma forward the package to Beta Unit?",
    "Where does the company send invoices?",
    "Where does Delta send messages?",
    "Where does Betamax send requests?",
    "In Notes.pdf slide 7, who sends reminders on Thursdays?",
    "Which division sends invoices every Friday?",
    "What is the date of Arrow Partners' proposal?",
    "What does Arrow Holdings produce?",
    "What is the name of the reporting company in Arrow Financial.pdf?",
    "What is the size of the USB connector?",
    "Which connector type does the device use?",
    "Who supplies the replacement connector?",
    "Are the chain links in good condition?",
    "How many links are on the shelf?",
    "What is the term of the Direct Link deal?",
    "What is the link to the client portal?",
    "Which link opens the website?",
    "Where is the hyperlink to the vendor?",
    "Which endpoint is used for the API?",
    "Which users are connected to Wi-Fi?",
    "How many basis points to target?",
    "Which sector gained 7 percentage points from March to May?",
    "What does the dotted line on this chart mean?",
    "Which line in the sales chart goes to zero?",
    "What is the peak of the dashed line in the plot?",
    "What is the maximum on the line graph?",
    "What does the lowest data point correspond to?",
    "What is the flowchart title?",
    "What is the caption of the process flowchart?",
    "Where is the delivery date in the flowchart?",
    "Which shipping route is listed?",
    "What is the flow rate through the pipe?",
    "What sentence appears on line 5?",
    "What does the fourth line of text say?",
    "What are the lines of business?",
    "Which account has connected users?",
    "Which schedule shows the lead time for dispatch?",
)

LINKS = (
    "Where do the two arrows meet?",
    "Does an arrow enter Gamma?",
    "Does an arrow exit Beta Unit?",
    "Where does the arrow begin?",
    "How many arrows leave the box?",
    "Which block does the arrow coming from Gamma reach?",
    "Where does the connector attached to Beta Unit end?",
    "In Notes.pdf slide 7, where does Beta Unit send e-mail?",
    "Who gets the packet from Gamma?",
    "Does Gamma forward packets to Beta Unit?",
    "Which step receives invoices from Beta Unit?",
    "Does Gamma send error logs to Missing?",
    "Is Gamma upstream of Beta Unit?",
    "What does Beta Unit point down to?",
    "What does Beta Unit point up to?",
    "Does Beta Unit point left to Gamma?",
    "Does Beta Unit point right to Gamma?",
    "Is there a line connecting Beta Unit and Gamma?",
    "Is there a connection joining Beta Unit to Gamma?",
    "Which shape is joined to Beta Unit?",
    "Which node is linked with Gamma?",
    "Which node sends an arrow into Gamma?",
    "Who receives data from the hub in this diagram?",
    "Where does the arrow leaving Alpha end?",
    "What does the vertical arrow on the graph point to?",
    "Beta Unit → Gamma?",
    "Where does Gamma terminate?",
    "What label appears on the connector from Alpha?",
    "Are Alpha and Beta joined?",
    "Which nodes have direct connections to Gamma?",
    "What has a direct path to Gamma?",
    "Does Alpha connect to Beta?",
    "What points to Beta?",
    "Does Alpha send the arrow right to Gamma?",
    "Which boxes receive arrows directly from Beta Unit?",
    "Is there a line between Gamma and Delta in this org chart?",
)


class DispatchTests(unittest.TestCase):
    def test_ordinary(self):
        for q in ORDINARY:
            with self.subTest(q=q):
                self.assertFalse(guard_relationship(q, [PAGE]))

    def test_links(self):
        for q in LINKS:
            with self.subTest(q=q):
                self.assertTrue(guard_relationship(q, [PAGE]))

    def test_scope(self):
        q = "Where does Beta Unit send e-mail?"
        for rows in (
            [],
            [dict(PAGE, page=9)],
            [dict(PAGE, revision="c")],
            [dict(PAGE, connections={})],
        ):
            with self.subTest(rows=rows):
                self.assertFalse(guard_relationship(q, rows))


if __name__ == "__main__":
    unittest.main()


class PredicateTests(unittest.TestCase):
    def test_word_order_and_direction(self):
        from page_evidence import verified_attachments
        from tests.test_evidence import example

        row, _ = example()
        for query in (
            "Is there a direct arrow from Start to Finish?",
            "Does an arrow point from Start to Finish?",
            "Where does the arrow leaving Start end?",
            "Which boxes get arrows from Start?",
            "Does the arrow from Start point to Finish?",
            "Is there a line connecting Start and Finish?",
            "Which box in Links.pptx has an arrow pointing to Finish?",
            "Where does Start point right to?",
        ):
            self.assertTrue(guard_relationship(query, [row]), query)
            self.assertTrue(verified_attachments(row, query), query)
        for query in (
            "Does an arrow point from Finish to Start?",
            "Which box does the arrow leaving Finish lead to?",
            "Does Start point left to Finish?",
            "Is there a direct red arrow from Start to Finish?",
            "Are Start and Finish connected in both directions?",
            "Where does Start send the second package?",
            "Do Finish and Start connect through Middle?",
        ):
            self.assertTrue(guard_relationship(query, [row]), query)
            self.assertFalse(verified_attachments(row, query), query)

    def test_explicit_direction_with_numbers_does_not_bypass_the_guard(self):
        for query in (
            "Does Start lead towards Finish?",
            "Does Finish lead toward Start?",
            "Is Finish joined with Start?",
            "Is there an arrow drawn between Start and Finish?",
            "Does the arrow originate at Start?",
            "Does the arrow next to Finish end at Start?",
            "Is there a direct connection going from Finish to Start?",
            "Is Start connected to the “10%” node?",
        ):
            self.assertTrue(guard_relationship(query, [PAGE]), query)
