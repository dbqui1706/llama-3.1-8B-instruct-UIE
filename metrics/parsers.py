from typing import Set, Tuple
from logging import getLogger
import re

logger = getLogger(__name__)
logger.debug("parsers.py loaded")


class TaskParsers:
    @staticmethod
    def remove_special_chars(text):
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        # remove extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    @staticmethod
    def parse_ner(text: str):
        """
        Parse NER output format: 'entity_type: entity_mention' separated by '|'
        """
        if not text or text.strip().lower() == 'none' or text is None:
            return set()

        return set([TaskParsers.remove_special_chars(e) for e in text.split('|') if e.strip()])

    @staticmethod
    def parse_re(text: str):
        """
        Parse RE output format: 'relation_type: head_entity -> tail_entity' separated by '|'
        """
        if not text or text.strip().lower() == 'none' or text.strip().lower() == 'nan' or text is None:
            return set()
        return set([part.strip() for part in text.split('|')])

    @staticmethod
    def parse_ee(text: str):
        """
        Parse EE: 'event_type: trigger | role1: arg1 | role2: arg2' separated by '||'
        Simplified to return set of complete event strings
        """
        if not text or text.strip().lower() == 'none' or text is None:
            return set()

        # Split by '||' for multiple events, return each event as a string
        events = set()
        for event_part in text.split('||'):
            event_part = event_part.strip()
            if event_part:
                events.add(event_part)
        return events

    @staticmethod
    def parse_eet(text: str):
        """
        Parse Event Trigger: Extract only 'event_type: trigger' parts
        """
        if not text or text.strip().lower() == 'none' or text is None:
            return set()

        triggers = set()
        for event_part in text.split('||'):
            event_part = event_part.strip()
            if not event_part:
                continue

            # Get first component (event_type: trigger)
            components = event_part.split('|')
            if components and ':' in components[0]:
                triggers.add(components[0].strip())

        return triggers

    @staticmethod
    def parse_eea(text: str):
        """
        Parse Event Arguments: Extract 'role: argument' parts
        """
        if not text or text.strip().lower() == 'none' or text is None:
            return set()

        arguments = set()
        for event_part in text.split('||'):
            event_part = event_part.strip()
            if not event_part:
                continue

            components = event_part.split('|')
            for comp in components[1:]:
                comp = comp.strip()
                if ':' in comp:
                    arguments.add(comp)

        return arguments