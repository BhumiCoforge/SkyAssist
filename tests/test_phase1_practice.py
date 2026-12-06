from datetime import date

import pytest

from phase1_practice.banking import Bank, BankError, CurrentAccount, SavingsAccount
from phase1_practice.employee import Developer, Employee, Intern, Manager, total_payroll, save_report
from phase1_practice.library import Book, DVD, Library, LibraryError, Magazine
from phase1_practice.student import Student, StudentError, StudentRegister


def test_student_grades_topper_and_json_roundtrip(tmp_path):
    reg = StudentRegister()
    a, b = Student(1, "Asha"), Student(2, "Ravi")
    a.add_mark("maths", 90); a.add_mark("science", 80)
    b.add_mark("maths", 50)
    reg.add(a); reg.add(b)
    assert a.average() == 85 and a.grade() == "A" and b.grade() == "C"
    assert reg.topper().name == "Asha"
    reg.save(tmp_path / "s.json")
    assert StudentRegister.load(tmp_path / "s.json").get(1).marks == {"maths": 90, "science": 80}


def test_student_errors():
    with pytest.raises(StudentError):
        Student(1, "A").add_mark("x", 101)
    reg = StudentRegister(); reg.add(Student(1, "A"))
    with pytest.raises(StudentError):
        reg.add(Student(1, "B"))
    with pytest.raises(StudentError):
        reg.get(9)


def test_employee_polymorphism_and_abstract_base(tmp_path):
    team = [Manager(1, "Meera", 100000, bonus=20000), Developer(2, "Dev", 80000, overtime_hours=10),
            Intern(3, "Ira", 15000)]
    assert [e.monthly_pay() for e in team] == [120000, 85000, 15000]     # same call, different behaviour
    assert total_payroll(team) == 220000
    assert "Developer" in team[1].describe()
    save_report(team, tmp_path / "r.json")
    assert (tmp_path / "r.json").exists()
    with pytest.raises(TypeError):
        Employee(9, "abstract")                                          # cannot create the abstract class


def test_library_loan_periods_and_fines_differ_by_item():
    lib = Library()
    for item in (Book(1, "Python"), Magazine(2, "Wired"), DVD(3, "Movie")):
        lib.add(item)
    day = date(2026, 12, 1)
    assert [lib.borrow(i, "asha", day) for i in (1, 2, 3)] == [date(2026, 12, 22), date(2026, 12, 8), date(2026, 12, 4)]
    assert lib.give_back(1, date(2026, 12, 25)) == 3 * 2.0              # book: 3 days late
    assert lib.give_back(3, date(2026, 12, 6)) == 2 * 5.0               # DVD: 2 days late, higher fine
    assert lib.give_back(2, date(2026, 12, 8)) == 0
    with pytest.raises(LibraryError):
        lib.give_back(2, day)
    lib.borrow(1, "ravi", day)
    with pytest.raises(LibraryError):
        lib.borrow(1, "asha", day)


def test_banking_withdraw_rules_differ_by_account_type(tmp_path):
    bank = Bank()
    sav, cur = SavingsAccount("S1", "Asha", 5000), CurrentAccount("C1", "Asha", 1000)
    bank.open(sav); bank.open(cur)
    assert (sav.available(), cur.available()) == (4000, 6000)
    with pytest.raises(BankError):
        sav.withdraw(4500)                                               # would break the minimum balance
    cur.withdraw(5000)                                                   # overdraft allowed
    assert cur.balance == -4000
    bank.transfer("S1", "C1", 1000)
    assert (sav.balance, cur.balance) == (4000, -3000)
    with pytest.raises(BankError):
        bank.transfer("S1", "C1", 99999)
    assert (sav.balance, cur.balance) == (4000, -3000)                   # failed transfer moved nothing
    assert sav.add_interest(10) == 400
    bank.save_statement("S1", tmp_path / "st.json")
    assert (tmp_path / "st.json").exists()
    with pytest.raises(BankError):
        bank.open(SavingsAccount("S1", "X"))
