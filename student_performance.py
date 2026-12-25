
PASS_MARK = 40


def get_grade(mark):
    """Return a letter grade for a mark out of 100."""
    if mark >= 90:
        return "A+"
    elif mark >= 80:
        return "A"
    elif mark >= 70:
        return "B"
    elif mark >= 60:
        return "C"
    elif mark >= 50:
        return "D"
    else:
        return "F"


def get_mark(subject):
    """Ask for a valid mark between 0 and 100."""
    while True:
        try:
            mark = float(input("Enter marks for " + subject + " (0-100): "))
            if 0 <= mark <= 100:
                return mark
            print("Marks must be between 0 and 100. Please try again.")
        except ValueError:
            print("Please enter a number.")


def print_report(student_name, marks):
    """Calculate and display the student's performance."""
    total = sum(marks.values())
    average = total / len(marks)
    passed_all = all(mark >= PASS_MARK for mark in marks.values())

    print("\n" + "=" * 42)
    print("STUDENT PERFORMANCE REPORT")
    print("=" * 42)
    print("Student: " + student_name)
    print("\nSubject              Marks   Grade   Status")
    print("-" * 42)

    for subject, mark in marks.items():
        grade = get_grade(mark)
        status = "Pass" if mark >= PASS_MARK else "Fail"
        print("{:<20} {:>5.1f}   {:<5}   {}".format(subject, mark, grade, status))

    print("-" * 42)
    print("Total marks: {:.1f} / {:.1f}".format(total, len(marks) * 100))
    print("Average:     {:.2f}%".format(average))
    print("Overall:     {}".format("PASS" if passed_all else "FAIL"))
    print("=" * 42)


def main():
    print("Student Marks and Academic Performance")
    student_name = input("Enter student name: ").strip()
    if not student_name:
        student_name = "Student"

    while True:
        try:
            subject_count = int(input("How many subjects? "))
            if subject_count > 0:
                break
            print("Enter at least one subject.")
        except ValueError:
            print("Please enter a whole number.")

    marks = {}
    for number in range(subject_count):
        while True:
            subject = input("Enter the name of subject {}: ".format(number + 1)).strip()
            if not subject:
                print("Subject name cannot be empty.")
            elif subject in marks:
                print("That subject has already been entered.")
            else:
                marks[subject] = get_mark(subject)
                break

    print_report(student_name, marks)


if __name__ == "__main__":
    main()
