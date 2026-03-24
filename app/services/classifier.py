# app/services/classifier.py
import re


class QueryClassifier:
    def _has_word(self, text: str, word: str) -> bool:
        return re.search(rf"\b{re.escape(word)}\b", text) is not None

    def classify(self, query: str) -> str:
        q = (query or "").lower().strip()

        ticket_keywords = ["fix", "broken", "error", "incident", "issue", "failure", "bug", "crash"]
        inventory_keywords = ["located", "stock", "inventory", "asset"]  # avoid broad "where/find"

        # IMPORTANT:
        # Don't treat generic "event" as a log-analysis signal (collides with calendar/event reminders).
        # Only route to log_analysis on explicit log phrases or log-specific keywords.
        log_keywords = ["log", "logs", "trace", "exception", "debug", "monitor"]
        log_phrases = [
            "event log",
            "event viewer",
            "event id",
            "stack trace",
            "stacktrace",
            "syslog",
            "splunk",
            "kibana",
        ]

        login_keywords = ["login", "log in", "sign in", "signin", "password", "ldap", "sso", "mfa", "2fa"]
        product_keywords = ["how", "what is", "explain", "guide", "policy", "process", "manual", "steps"]

        if any(kw in q for kw in ticket_keywords):
            return "ticket"
        if any(kw in q for kw in login_keywords):
            return "product_info"
        if any(kw in q for kw in inventory_keywords):
            return "inventory"

        # "how/steps/guide" should route to product_info BEFORE log_analysis,
        # unless the query explicitly mentions log phrases like "event log".
        if any(kw in q for kw in product_keywords):
            return "product_info"

        if any(p in q for p in log_phrases) or any(self._has_word(q, kw) for kw in log_keywords):
            return "log_analysis"

        return "general"


classifier = QueryClassifier()