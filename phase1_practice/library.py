"""Library system: inheritance and polymorphism (loan periods differ per item type), exceptions."""
from datetime import date, timedelta


class LibraryError(Exception):
    pass


class Item:
    loan_days = 14
    daily_fine = 2.0

    def __init__(self, item_id: int, title: str):
        self.item_id, self.title = item_id, title
        self.borrower: str | None = None
        self.due: date | None = None

    def fine(self, returned_on: date) -> float:
        late = (returned_on - self.due).days if self.due else 0
        return max(late, 0) * self.daily_fine


class Book(Item):
    loan_days = 21


class Magazine(Item):
    loan_days = 7
    daily_fine = 1.0


class DVD(Item):
    loan_days = 3
    daily_fine = 5.0


class Library:
    def __init__(self):
        self.items: dict[int, Item] = {}

    def add(self, item: Item) -> None:
        self.items[item.item_id] = item

    def _item(self, item_id: int) -> Item:
        if item_id not in self.items:
            raise LibraryError(f"No item {item_id}")
        return self.items[item_id]

    def borrow(self, item_id: int, member: str, today: date) -> date:
        item = self._item(item_id)
        if item.borrower:
            raise LibraryError(f"'{item.title}' is already borrowed")
        item.borrower, item.due = member, today + timedelta(days=item.loan_days)
        return item.due

    def give_back(self, item_id: int, today: date) -> float:
        item = self._item(item_id)
        if not item.borrower:
            raise LibraryError(f"'{item.title}' was not borrowed")
        fine = item.fine(today)
        item.borrower = item.due = None
        return fine
