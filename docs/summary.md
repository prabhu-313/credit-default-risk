# Summary: deciding who gets a loan

## The question

When someone applies for a loan, the lender has to say yes or no. Saying yes to a person who repays earns money; saying yes to a person who does not repay loses much more. This project builds a tool that estimates, for each applicant, the chance that they will not repay, and turns that chance into a yes or no.

It uses public data from Home Credit, a lender that published about 300,000 past applications on Kaggle, together with what happened to each loan and each applicant's earlier borrowing history.

## What the tool does

1. **It estimates a chance of not repaying** for each applicant, from about 160 facts about them: income and loan size, credit history with other lenders, how they repaid earlier loans, and scores from outside credit agencies.
2. **It compares that chance with a break-even point.** We assumed that a repaid loan earns 10% of the amount lent and an unpaid loan loses 60% of it. On those assumptions, lending is worthwhile when the chance of not repaying is below about 14%. Below that the tool says yes; above it, no.
3. **It gives reasons for every no,** in plain words such as "external credit scores" or "instalment repayment record".

## How well it works

The tool was tested once, at the very end, on about 61,000 applicants it had never seen. Nothing was adjusted after that test.

- It **approves about 85 in every 100 applicants.**
- Among those it approves, **about 5 in 100 fail to repay**, against about 8 in 100 if everyone were approved, and the same 8 in 100 if the same number of people were picked at random.
- On our cost assumptions, it **earns about 23% more** than approving everyone.
- When it says an applicant has a 10% chance of not repaying, about 10% of such applicants really do not repay: its estimates can be taken at face value.
- The cost of being careful: about 1 in 8 people who would have repaid are turned down.

## What was checked besides accuracy

- **Why it decides as it does.** The outside credit scores matter most, followed by the size of the loan against what it buys and the person's repayment record.
- **Whether other applicants look different.** A second group of applicants from the same release, without outcomes, looks similar overall, though it holds a different mix of loan types.
- **How it treats groups.** Men and younger applicants are turned down more often than women and older applicants. In the data they also fail to repay more often, which explains most of the gap, but not all of it: the tool slightly overstates the risk of women and understates that of men.

## What it is not

This is a learning project built on public data. It is **not a lending tool** and was not checked against any lending law.

## Main limitations

- **The costs are assumed.** Different margins and losses would move the break-even point and every profit figure.
- **No dates.** The data has no application dates, so we could not test how the tool performs on later applicants.
- **Only past approvals.** The data contains only people Home Credit approved before; we cannot tell how the tool would judge people the lender used to turn away.
- **Age is used.** Age helps the prediction and occasionally appears as a reason for a no, which a real lender would need to review.

More detail, with every figure and its uncertainty, is in the project README.
