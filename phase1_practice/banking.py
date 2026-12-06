"""Banking system: inheritance, polymorphism (withdraw rules differ), exceptions, JSON statements."""
import json
from pathlib import Path


class BankError(Exception):
    pass


class Account:
    def __init__(self, number: str, owner: str, balance: float = 0):
        self.number, self.owner, self.balance = number, owner, balance
        self.history: list[tuple[str, float]] = []

    def deposit(self, amount: float) -> None:
        if amount <= 0:
            raise BankError("Deposit must be positive")
        self.balance += amount
        self.history.append(("deposit", amount))

    def available(self) -> float:
        """How much can be withdrawn. Subclasses change this: that is polymorphism."""
        return self.balance

    def withdraw(self, amount: float) -> None:
        if amount <= 0:
            raise BankError("Withdrawal must be positive")
        if amount > self.available():
            raise BankError("Insufficient funds")
        self.balance -= amount
        self.history.append(("withdraw", amount))


class SavingsAccount(Account):
    MIN_BALANCE = 1000

    def available(self) -> float:
        return max(self.balance - self.MIN_BALANCE, 0)

    def add_interest(self, rate_percent: float) -> float:
        interest = round(self.balance * rate_percent / 100, 2)
        self.deposit(interest)
        return interest


class CurrentAccount(Account):
    OVERDRAFT = 5000

    def available(self) -> float:
        return self.balance + self.OVERDRAFT


class Bank:
    def __init__(self):
        self.accounts: dict[str, Account] = {}

    def open(self, account: Account) -> None:
        if account.number in self.accounts:
            raise BankError(f"Account {account.number} already exists")
        self.accounts[account.number] = account

    def transfer(self, source: str, target: str, amount: float) -> None:
        a, b = self._get(source), self._get(target)
        a.withdraw(amount)          # raises before anything moves if funds are short
        b.deposit(amount)

    def _get(self, number: str) -> Account:
        if number not in self.accounts:
            raise BankError(f"No account {number}")
        return self.accounts[number]

    def save_statement(self, number: str, path) -> None:
        acc = self._get(number)
        Path(path).write_text(json.dumps(
            dict(number=acc.number, owner=acc.owner, balance=acc.balance, history=acc.history), indent=2))
