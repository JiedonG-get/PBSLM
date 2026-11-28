"""Executable location and possession rules over versioned discrete relations."""


class RelationalProgram:
    def __init__(self, history_limit=64):
        if history_limit < 2:
            raise ValueError("location history requires at least two visits")
        self.locations = {}
        self.owners = {}
        self.history = {}
        self.history_limit = history_limit
        self.version = 0

    def locate(self, subject, value, evidence):
        self.locations[subject] = value, evidence
        history = self.history.setdefault(subject, [])
        if not history or history[-1][0] != value:
            history.append((value, evidence))
            del history[:-self.history_limit]
        else:
            history[-1] = value, evidence

    def apply(self, instruction, source):
        operation, subject, value = instruction.operation, instruction.subject, instruction.value
        if operation == "move":
            self.locate(subject, value, (source,))
            for item, (owner, evidence) in self.owners.items():
                if owner == subject:
                    self.locate(item, value, (*evidence, source))
        elif operation == "take":
            self.owners[value] = subject, (source,)
            self.locations.pop(value, None)
            location, evidence = self.answer(subject)
            if location is not None:
                self.locate(value, location, (source, *evidence))
        elif operation == "drop":
            location, evidence = self.answer(subject)
            self.owners.pop(value, None)
            if location is None:
                self.locations.pop(value, None)
            else:
                self.locate(value, location, (*evidence, source))
        elif operation == "query":
            return self.answer(subject)
        elif operation == "before_query":
            visits = self.history.get(subject, ())
            for index in range(len(visits) - 1, 0, -1):
                if visits[index][0] == value:
                    prior, evidence = visits[index - 1]
                    return prior, tuple(dict.fromkeys((*evidence, *visits[index][1])))
            return None, ()
        elif operation == "ignore":
            return None, ()
        else:
            raise ValueError("unsupported relational instruction")
        self.version += 1
        return None, ()

    def answer(self, subject):
        ownership = self.owners.get(subject)
        if ownership is not None:
            owner, evidence = ownership
            location, supporting = self.locations.get(owner, (None, ()))
            return location, (*evidence, *supporting)
        return self.locations.get(subject, (None, ()))

    def snapshot(self):
        return {"version": self.version, "locations": self.locations, "owners": self.owners, "history": self.history}
