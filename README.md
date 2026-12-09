# MLE-grep: training a small model to find code

[![Dataset: nyamkhuu/MLE-grep](https://img.shields.io/badge/Dataset-nyamkhuu%2FMLE--grep-FFD21E?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI5NSIgaGVpZ2h0PSI4OCIgZmlsbD0ibm9uZSI%2BPHBhdGggZmlsbD0iI0ZGRDIxRSIgZD0iTTQ3LjIxIDc2LjVhMzQuNzUgMzQuNzUgMCAxIDAgMC02OS41IDM0Ljc1IDM0Ljc1IDAgMCAwIDAgNjkuNVoiIC8%2BPHBhdGggZmlsbD0iI0ZGOUQwQiIgZD0iTTgxLjk2IDQxLjc1YTM0Ljc1IDM0Ljc1IDAgMSAwLTY5LjUgMCAzNC43NSAzNC43NSAwIDAgMCA2OS41IDBabS03My41IDBhMzguNzUgMzguNzUgMCAxIDEgNzcuNSAwIDM4Ljc1IDM4Ljc1IDAgMCAxLTc3LjUgMFoiIC8%2BPHBhdGggZmlsbD0iIzNBM0I0NSIgZD0iTTU4LjUgMzIuM2MxLjI4LjQ0IDEuNzggMy4wNiAzLjA3IDIuMzhhNSA1IDAgMSAwLTYuNzYtMi4wN2MuNjEgMS4xNSAyLjU1LS43MiAzLjctLjMyWk0zNC45NSAzMi4zYy0xLjI4LjQ0LTEuNzkgMy4wNi0zLjA3IDIuMzhhNSA1IDAgMSAxIDYuNzYtMi4wN2MtLjYxIDEuMTUtMi41Ni0uNzItMy43LS4zMloiIC8%2BPHBhdGggZmlsbD0iI0ZGMzIzRCIgZD0iTTQ2Ljk2IDU2LjI5YzkuODMgMCAxMy04Ljc2IDEzLTEzLjI2IDAtMi4zNC0xLjU3LTEuNi00LjA5LS4zNi0yLjMzIDEuMTUtNS40NiAyLjc0LTguOSAyLjc0LTcuMTkgMC0xMy02Ljg4LTEzLTIuMzhzMy4xNiAxMy4yNiAxMyAxMy4yNloiIC8%2BPHBhdGggZmlsbD0iIzNBM0I0NSIgZmlsbC1ydWxlPSJldmVub2RkIiBkPSJNMzkuNDMgNTRhOC43IDguNyAwIDAgMSA1LjMtNC40OWMuNC0uMTIuODEuNTcgMS4yNCAxLjI4LjQuNjguODIgMS4zNyAxLjI0IDEuMzcuNDUgMCAuOS0uNjggMS4zMy0xLjM1LjQ1LS43Ljg5LTEuMzggMS4zMi0xLjI1YTguNjEgOC42MSAwIDAgMSA1IDQuMTdjMy43My0yLjk0IDUuMS03Ljc0IDUuMS0xMC43IDAtMi4zNC0xLjU3LTEuNi00LjA5LS4zNmwtLjE0LjA3Yy0yLjMxIDEuMTUtNS4zOSAyLjY3LTguNzcgMi42N3MtNi40NS0xLjUyLTguNzctMi42N2MtMi42LTEuMjktNC4yMy0yLjEtNC4yMy4yOSAwIDMuMDUgMS40NiA4LjA2IDUuNDcgMTAuOTdaIiBjbGlwLXJ1bGU9ImV2ZW5vZGQiIC8%2BPHBhdGggZmlsbD0iI0ZGOUQwQiIgZD0iTTcwLjcxIDM3YTMuMjUgMy4yNSAwIDEgMCAwLTYuNSAzLjI1IDMuMjUgMCAwIDAgMCA2LjVaTTI0LjIxIDM3YTMuMjUgMy4yNSAwIDEgMCAwLTYuNSAzLjI1IDMuMjUgMCAwIDAgMCA2LjVaTTE3LjUyIDQ4Yy0xLjYyIDAtMy4wNi42Ni00LjA3IDEuODdhNS45NyA1Ljk3IDAgMCAwLTEuMzMgMy43NiA3LjEgNy4xIDAgMCAwLTEuOTQtLjNjLTEuNTUgMC0yLjk1LjU5LTMuOTQgMS42NmE1LjggNS44IDAgMCAwLS44IDcgNS4zIDUuMyAwIDAgMC0xLjc5IDIuODJjLS4yNC45LS40OCAyLjguOCA0Ljc0YTUuMjIgNS4yMiAwIDAgMC0uMzcgNS4wMmMxLjAyIDIuMzIgMy41NyA0LjE0IDguNTIgNi4xIDMuMDcgMS4yMiA1Ljg5IDIgNS45MSAyLjAxYTQ0LjMzIDQ0LjMzIDAgMCAwIDEwLjkzIDEuNmM1Ljg2IDAgMTAuMDUtMS44IDEyLjQ2LTUuMzQgMy44OC01LjY5IDMuMzMtMTAuOS0xLjctMTUuOTItMi43Ny0yLjc4LTQuNjItNi44Ny01LTcuNzctLjc4LTIuNjYtMi44NC01LjYyLTYuMjUtNS42MmE1LjcgNS43IDAgMCAwLTQuNiAyLjQ2Yy0xLTEuMjYtMS45OC0yLjI1LTIuODYtMi44MkE3LjQgNy40IDAgMCAwIDE3LjUyIDQ4Wm0wIDRjLjUxIDAgMS4xNC4yMiAxLjgyLjY1IDIuMTQgMS4zNiA2LjI1IDguNDMgNy43NiAxMS4xOC41LjkyIDEuMzcgMS4zMSAyLjE0IDEuMzEgMS41NSAwIDIuNzUtMS41My4xNS0zLjQ4LTMuOTItMi45My0yLjU1LTcuNzItLjY4LTguMDEuMDgtLjAyLjE3LS4wMi4yNC0uMDIgMS43IDAgMi40NSAyLjkzIDIuNDUgMi45M3MyLjIgNS41MiA1Ljk4IDkuM2MzLjc3IDMuNzcgMy45NyA2LjggMS4yMiAxMC44My0xLjg4IDIuNzUtNS40NyAzLjU4LTkuMTYgMy41OC0zLjgxIDAtNy43My0uOS05LjkyLTEuNDYtLjExLS4wMy0xMy40NS0zLjgtMTEuNzYtNyAuMjgtLjU0Ljc1LS43NiAxLjM0LS43NiAyLjM4IDAgNi43IDMuNTQgOC41NyAzLjU0LjQxIDAgLjctLjE3LjgzLS42Ljc5LTIuODUtMTIuMDYtNC4wNS0xMC45OC04LjE3LjItLjczLjcxLTEuMDIgMS40NC0xLjAyIDMuMTQgMCAxMC4yIDUuNTMgMTEuNjggNS41My4xMSAwIC4yLS4wMy4yNC0uMS43NC0xLjIuMzMtMi4wNC00LjktNS4yLTUuMjEtMy4xNi04Ljg4LTUuMDYtNi44LTcuMzMuMjQtLjI2LjU4LS4zOCAxLS4zOCAzLjE3IDAgMTAuNjYgNi44MiAxMC42NiA2LjgyczIuMDIgMi4xIDMuMjUgMi4xYy4yOCAwIC41Mi0uMS42OC0uMzguODYtMS40Ni04LjA2LTguMjItOC41Ni0xMS4wMS0uMzQtMS45LjI0LTIuODUgMS4zMS0yLjg1WiIgLz48cGF0aCBmaWxsPSIjRkZEMjFFIiBkPSJNMzguNiA3Ni42OWMyLjc1LTQuMDQgMi41NS03LjA3LTEuMjItMTAuODQtMy43OC0zLjc3LTUuOTgtOS4zLTUuOTgtOS4zcy0uODItMy4yLTIuNjktMi45Yy0xLjg3LjMtMy4yNCA1LjA4LjY4IDguMDEgMy45MSAyLjkzLS43OCA0LjkyLTIuMjkgMi4xNy0xLjUtMi43NS01LjYyLTkuODItNy43Ni0xMS4xOC0yLjEzLTEuMzUtMy42My0uNi0zLjEzIDIuMi41IDIuNzkgOS40MyA5LjU1IDguNTYgMTEtLjg3IDEuNDctMy45My0xLjcxLTMuOTMtMS43MXMtOS41Ny04LjcxLTExLjY2LTYuNDRjLTIuMDggMi4yNyAxLjU5IDQuMTcgNi44IDcuMzMgNS4yMyAzLjE2IDUuNjQgNCA0LjkgNS4yLS43NSAxLjItMTIuMjgtOC41My0xMy4zNi00LjQtMS4wOCA0LjExIDExLjc3IDUuMyAxMC45OCA4LjE1LS44IDIuODUtOS4wNi01LjM4LTEwLjc0LTIuMTgtMS43IDMuMjEgMTEuNjUgNi45OCAxMS43NiA3LjAxIDQuMyAxLjEyIDE1LjI1IDMuNDkgMTkuMDgtMi4xMloiIC8%2BPHBhdGggZmlsbD0iI0ZGOUQwQiIgZD0iTTc3LjQgNDhjMS42MiAwIDMuMDcuNjYgNC4wNyAxLjg3YTUuOTcgNS45NyAwIDAgMSAxLjMzIDMuNzYgNy4xIDcuMSAwIDAgMSAxLjk1LS4zYzEuNTUgMCAyLjk1LjU5IDMuOTQgMS42NmE1LjggNS44IDAgMCAxIC44IDcgNS4zIDUuMyAwIDAgMSAxLjc4IDIuODJjLjI0LjkuNDggMi44LS44IDQuNzRhNS4yMiA1LjIyIDAgMCAxIC4zNyA1LjAyYy0xLjAyIDIuMzItMy41NyA0LjE0LTguNTEgNi4xLTMuMDggMS4yMi01LjkgMi01LjkyIDIuMDFhNDQuMzMgNDQuMzMgMCAwIDEtMTAuOTMgMS42Yy01Ljg2IDAtMTAuMDUtMS44LTEyLjQ2LTUuMzQtMy44OC01LjY5LTMuMzMtMTAuOSAxLjctMTUuOTIgMi43OC0yLjc4IDQuNjMtNi44NyA1LjAxLTcuNzcuNzgtMi42NiAyLjgzLTUuNjIgNi4yNC01LjYyYTUuNyA1LjcgMCAwIDEgNC42IDIuNDZjMS0xLjI2IDEuOTgtMi4yNSAyLjg3LTIuODJBNy40IDcuNCAwIDAgMSA3Ny40IDQ4Wm0wIDRjLS41MSAwLTEuMTMuMjItMS44Mi42NS0yLjEzIDEuMzYtNi4yNSA4LjQzLTcuNzYgMTEuMThhMi40MyAyLjQzIDAgMCAxLTIuMTQgMS4zMWMtMS41NCAwLTIuNzUtMS41My0uMTQtMy40OCAzLjkxLTIuOTMgMi41NC03LjcyLjY3LTguMDFhMS41NCAxLjU0IDAgMCAwLS4yNC0uMDJjLTEuNyAwLTIuNDUgMi45My0yLjQ1IDIuOTNzLTIuMiA1LjUyLTUuOTcgOS4zYy0zLjc4IDMuNzctMy45OCA2LjgtMS4yMiAxMC44MyAxLjg3IDIuNzUgNS40NyAzLjU4IDkuMTUgMy41OCAzLjgyIDAgNy43My0uOSA5LjkzLTEuNDYuMS0uMDMgMTMuNDUtMy44IDExLjc2LTctLjI5LS41NC0uNzUtLjc2LTEuMzQtLjc2LTIuMzggMC02LjcxIDMuNTQtOC41NyAzLjU0LS40MiAwLS43MS0uMTctLjgzLS42LS44LTIuODUgMTIuMDUtNC4wNSAxMC45Ny04LjE3LS4xOS0uNzMtLjctMS4wMi0xLjQ0LTEuMDItMy4xNCAwLTEwLjIgNS41My0xMS42OCA1LjUzLS4xIDAtLjE5LS4wMy0uMjMtLjEtLjc0LTEuMi0uMzQtMi4wNCA0Ljg4LTUuMiA1LjIzLTMuMTYgOC45LTUuMDYgNi44LTcuMzMtLjIzLS4yNi0uNTctLjM4LS45OC0uMzgtMy4xOCAwLTEwLjY3IDYuODItMTAuNjcgNi44MnMtMi4wMiAyLjEtMy4yNCAyLjFhLjc0Ljc0IDAgMCAxLS42OC0uMzhjLS44Ny0xLjQ2IDguMDUtOC4yMiA4LjU1LTExLjAxLjM0LTEuOS0uMjQtMi44NS0xLjMxLTIuODVaIiAvPjxwYXRoIGZpbGw9IiNGRkQyMUUiIGQ9Ik01Ni4zMyA3Ni42OWMtMi43NS00LjA0LTIuNTYtNy4wNyAxLjIyLTEwLjg0IDMuNzctMy43NyA1Ljk3LTkuMyA1Ljk3LTkuM3MuODItMy4yIDIuNy0yLjljMS44Ni4zIDMuMjMgNS4wOC0uNjggOC4wMS0zLjkyIDIuOTMuNzggNC45MiAyLjI4IDIuMTcgMS41MS0yLjc1IDUuNjMtOS44MiA3Ljc2LTExLjE4IDIuMTMtMS4zNSAzLjY0LS42IDMuMTMgMi4yLS41IDIuNzktOS40MiA5LjU1LTguNTUgMTEgLjg2IDEuNDcgMy45Mi0xLjcxIDMuOTItMS43MXM5LjU4LTguNzEgMTEuNjYtNi40NGMyLjA4IDIuMjctMS41OCA0LjE3LTYuOCA3LjMzLTUuMjMgMy4xNi01LjYzIDQtNC45IDUuMi43NSAxLjIgMTIuMjgtOC41MyAxMy4zNi00LjQgMS4wOCA0LjExLTExLjc2IDUuMy0xMC45NyA4LjE1LjggMi44NSA5LjA1LTUuMzggMTAuNzQtMi4xOCAxLjY5IDMuMjEtMTEuNjUgNi45OC0xMS43NiA3LjAxLTQuMzEgMS4xMi0xNS4yNiAzLjQ5LTE5LjA4LTIuMTJaIiAvPjwvc3ZnPg%3D%3D)](https://huggingface.co/datasets/nyamkhuu/MLE-grep)
[![Model: nyamkhuu/K2-Horizon-3.7B-MLE-grep-lora64](https://img.shields.io/badge/Model-nyamkhuu%2FK2--Horizon--3.7B--MLE--grep--lora64-FFD21E?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI5NSIgaGVpZ2h0PSI4OCIgZmlsbD0ibm9uZSI%2BPHBhdGggZmlsbD0iI0ZGRDIxRSIgZD0iTTQ3LjIxIDc2LjVhMzQuNzUgMzQuNzUgMCAxIDAgMC02OS41IDM0Ljc1IDM0Ljc1IDAgMCAwIDAgNjkuNVoiIC8%2BPHBhdGggZmlsbD0iI0ZGOUQwQiIgZD0iTTgxLjk2IDQxLjc1YTM0Ljc1IDM0Ljc1IDAgMSAwLTY5LjUgMCAzNC43NSAzNC43NSAwIDAgMCA2OS41IDBabS03My41IDBhMzguNzUgMzguNzUgMCAxIDEgNzcuNSAwIDM4Ljc1IDM4Ljc1IDAgMCAxLTc3LjUgMFoiIC8%2BPHBhdGggZmlsbD0iIzNBM0I0NSIgZD0iTTU4LjUgMzIuM2MxLjI4LjQ0IDEuNzggMy4wNiAzLjA3IDIuMzhhNSA1IDAgMSAwLTYuNzYtMi4wN2MuNjEgMS4xNSAyLjU1LS43MiAzLjctLjMyWk0zNC45NSAzMi4zYy0xLjI4LjQ0LTEuNzkgMy4wNi0zLjA3IDIuMzhhNSA1IDAgMSAxIDYuNzYtMi4wN2MtLjYxIDEuMTUtMi41Ni0uNzItMy43LS4zMloiIC8%2BPHBhdGggZmlsbD0iI0ZGMzIzRCIgZD0iTTQ2Ljk2IDU2LjI5YzkuODMgMCAxMy04Ljc2IDEzLTEzLjI2IDAtMi4zNC0xLjU3LTEuNi00LjA5LS4zNi0yLjMzIDEuMTUtNS40NiAyLjc0LTguOSAyLjc0LTcuMTkgMC0xMy02Ljg4LTEzLTIuMzhzMy4xNiAxMy4yNiAxMyAxMy4yNloiIC8%2BPHBhdGggZmlsbD0iIzNBM0I0NSIgZmlsbC1ydWxlPSJldmVub2RkIiBkPSJNMzkuNDMgNTRhOC43IDguNyAwIDAgMSA1LjMtNC40OWMuNC0uMTIuODEuNTcgMS4yNCAxLjI4LjQuNjguODIgMS4zNyAxLjI0IDEuMzcuNDUgMCAuOS0uNjggMS4zMy0xLjM1LjQ1LS43Ljg5LTEuMzggMS4zMi0xLjI1YTguNjEgOC42MSAwIDAgMSA1IDQuMTdjMy43My0yLjk0IDUuMS03Ljc0IDUuMS0xMC43IDAtMi4zNC0xLjU3LTEuNi00LjA5LS4zNmwtLjE0LjA3Yy0yLjMxIDEuMTUtNS4zOSAyLjY3LTguNzcgMi42N3MtNi40NS0xLjUyLTguNzctMi42N2MtMi42LTEuMjktNC4yMy0yLjEtNC4yMy4yOSAwIDMuMDUgMS40NiA4LjA2IDUuNDcgMTAuOTdaIiBjbGlwLXJ1bGU9ImV2ZW5vZGQiIC8%2BPHBhdGggZmlsbD0iI0ZGOUQwQiIgZD0iTTcwLjcxIDM3YTMuMjUgMy4yNSAwIDEgMCAwLTYuNSAzLjI1IDMuMjUgMCAwIDAgMCA2LjVaTTI0LjIxIDM3YTMuMjUgMy4yNSAwIDEgMCAwLTYuNSAzLjI1IDMuMjUgMCAwIDAgMCA2LjVaTTE3LjUyIDQ4Yy0xLjYyIDAtMy4wNi42Ni00LjA3IDEuODdhNS45NyA1Ljk3IDAgMCAwLTEuMzMgMy43NiA3LjEgNy4xIDAgMCAwLTEuOTQtLjNjLTEuNTUgMC0yLjk1LjU5LTMuOTQgMS42NmE1LjggNS44IDAgMCAwLS44IDcgNS4zIDUuMyAwIDAgMC0xLjc5IDIuODJjLS4yNC45LS40OCAyLjguOCA0Ljc0YTUuMjIgNS4yMiAwIDAgMC0uMzcgNS4wMmMxLjAyIDIuMzIgMy41NyA0LjE0IDguNTIgNi4xIDMuMDcgMS4yMiA1Ljg5IDIgNS45MSAyLjAxYTQ0LjMzIDQ0LjMzIDAgMCAwIDEwLjkzIDEuNmM1Ljg2IDAgMTAuMDUtMS44IDEyLjQ2LTUuMzQgMy44OC01LjY5IDMuMzMtMTAuOS0xLjctMTUuOTItMi43Ny0yLjc4LTQuNjItNi44Ny01LTcuNzctLjc4LTIuNjYtMi44NC01LjYyLTYuMjUtNS42MmE1LjcgNS43IDAgMCAwLTQuNiAyLjQ2Yy0xLTEuMjYtMS45OC0yLjI1LTIuODYtMi44MkE3LjQgNy40IDAgMCAwIDE3LjUyIDQ4Wm0wIDRjLjUxIDAgMS4xNC4yMiAxLjgyLjY1IDIuMTQgMS4zNiA2LjI1IDguNDMgNy43NiAxMS4xOC41LjkyIDEuMzcgMS4zMSAyLjE0IDEuMzEgMS41NSAwIDIuNzUtMS41My4xNS0zLjQ4LTMuOTItMi45My0yLjU1LTcuNzItLjY4LTguMDEuMDgtLjAyLjE3LS4wMi4yNC0uMDIgMS43IDAgMi40NSAyLjkzIDIuNDUgMi45M3MyLjIgNS41MiA1Ljk4IDkuM2MzLjc3IDMuNzcgMy45NyA2LjggMS4yMiAxMC44My0xLjg4IDIuNzUtNS40NyAzLjU4LTkuMTYgMy41OC0zLjgxIDAtNy43My0uOS05LjkyLTEuNDYtLjExLS4wMy0xMy40NS0zLjgtMTEuNzYtNyAuMjgtLjU0Ljc1LS43NiAxLjM0LS43NiAyLjM4IDAgNi43IDMuNTQgOC41NyAzLjU0LjQxIDAgLjctLjE3LjgzLS42Ljc5LTIuODUtMTIuMDYtNC4wNS0xMC45OC04LjE3LjItLjczLjcxLTEuMDIgMS40NC0xLjAyIDMuMTQgMCAxMC4yIDUuNTMgMTEuNjggNS41My4xMSAwIC4yLS4wMy4yNC0uMS43NC0xLjIuMzMtMi4wNC00LjktNS4yLTUuMjEtMy4xNi04Ljg4LTUuMDYtNi44LTcuMzMuMjQtLjI2LjU4LS4zOCAxLS4zOCAzLjE3IDAgMTAuNjYgNi44MiAxMC42NiA2LjgyczIuMDIgMi4xIDMuMjUgMi4xYy4yOCAwIC41Mi0uMS42OC0uMzguODYtMS40Ni04LjA2LTguMjItOC41Ni0xMS4wMS0uMzQtMS45LjI0LTIuODUgMS4zMS0yLjg1WiIgLz48cGF0aCBmaWxsPSIjRkZEMjFFIiBkPSJNMzguNiA3Ni42OWMyLjc1LTQuMDQgMi41NS03LjA3LTEuMjItMTAuODQtMy43OC0zLjc3LTUuOTgtOS4zLTUuOTgtOS4zcy0uODItMy4yLTIuNjktMi45Yy0xLjg3LjMtMy4yNCA1LjA4LjY4IDguMDEgMy45MSAyLjkzLS43OCA0LjkyLTIuMjkgMi4xNy0xLjUtMi43NS01LjYyLTkuODItNy43Ni0xMS4xOC0yLjEzLTEuMzUtMy42My0uNi0zLjEzIDIuMi41IDIuNzkgOS40MyA5LjU1IDguNTYgMTEtLjg3IDEuNDctMy45My0xLjcxLTMuOTMtMS43MXMtOS41Ny04LjcxLTExLjY2LTYuNDRjLTIuMDggMi4yNyAxLjU5IDQuMTcgNi44IDcuMzMgNS4yMyAzLjE2IDUuNjQgNCA0LjkgNS4yLS43NSAxLjItMTIuMjgtOC41My0xMy4zNi00LjQtMS4wOCA0LjExIDExLjc3IDUuMyAxMC45OCA4LjE1LS44IDIuODUtOS4wNi01LjM4LTEwLjc0LTIuMTgtMS43IDMuMjEgMTEuNjUgNi45OCAxMS43NiA3LjAxIDQuMyAxLjEyIDE1LjI1IDMuNDkgMTkuMDgtMi4xMloiIC8%2BPHBhdGggZmlsbD0iI0ZGOUQwQiIgZD0iTTc3LjQgNDhjMS42MiAwIDMuMDcuNjYgNC4wNyAxLjg3YTUuOTcgNS45NyAwIDAgMSAxLjMzIDMuNzYgNy4xIDcuMSAwIDAgMSAxLjk1LS4zYzEuNTUgMCAyLjk1LjU5IDMuOTQgMS42NmE1LjggNS44IDAgMCAxIC44IDcgNS4zIDUuMyAwIDAgMSAxLjc4IDIuODJjLjI0LjkuNDggMi44LS44IDQuNzRhNS4yMiA1LjIyIDAgMCAxIC4zNyA1LjAyYy0xLjAyIDIuMzItMy41NyA0LjE0LTguNTEgNi4xLTMuMDggMS4yMi01LjkgMi01LjkyIDIuMDFhNDQuMzMgNDQuMzMgMCAwIDEtMTAuOTMgMS42Yy01Ljg2IDAtMTAuMDUtMS44LTEyLjQ2LTUuMzQtMy44OC01LjY5LTMuMzMtMTAuOSAxLjctMTUuOTIgMi43OC0yLjc4IDQuNjMtNi44NyA1LjAxLTcuNzcuNzgtMi42NiAyLjgzLTUuNjIgNi4yNC01LjYyYTUuNyA1LjcgMCAwIDEgNC42IDIuNDZjMS0xLjI2IDEuOTgtMi4yNSAyLjg3LTIuODJBNy40IDcuNCAwIDAgMSA3Ny40IDQ4Wm0wIDRjLS41MSAwLTEuMTMuMjItMS44Mi42NS0yLjEzIDEuMzYtNi4yNSA4LjQzLTcuNzYgMTEuMThhMi40MyAyLjQzIDAgMCAxLTIuMTQgMS4zMWMtMS41NCAwLTIuNzUtMS41My0uMTQtMy40OCAzLjkxLTIuOTMgMi41NC03LjcyLjY3LTguMDFhMS41NCAxLjU0IDAgMCAwLS4yNC0uMDJjLTEuNyAwLTIuNDUgMi45My0yLjQ1IDIuOTNzLTIuMiA1LjUyLTUuOTcgOS4zYy0zLjc4IDMuNzctMy45OCA2LjgtMS4yMiAxMC44MyAxLjg3IDIuNzUgNS40NyAzLjU4IDkuMTUgMy41OCAzLjgyIDAgNy43My0uOSA5LjkzLTEuNDYuMS0uMDMgMTMuNDUtMy44IDExLjc2LTctLjI5LS41NC0uNzUtLjc2LTEuMzQtLjc2LTIuMzggMC02LjcxIDMuNTQtOC41NyAzLjU0LS40MiAwLS43MS0uMTctLjgzLS42LS44LTIuODUgMTIuMDUtNC4wNSAxMC45Ny04LjE3LS4xOS0uNzMtLjctMS4wMi0xLjQ0LTEuMDItMy4xNCAwLTEwLjIgNS41My0xMS42OCA1LjUzLS4xIDAtLjE5LS4wMy0uMjMtLjEtLjc0LTEuMi0uMzQtMi4wNCA0Ljg4LTUuMiA1LjIzLTMuMTYgOC45LTUuMDYgNi44LTcuMzMtLjIzLS4yNi0uNTctLjM4LS45OC0uMzgtMy4xOCAwLTEwLjY3IDYuODItMTAuNjcgNi44MnMtMi4wMiAyLjEtMy4yNCAyLjFhLjc0Ljc0IDAgMCAxLS42OC0uMzhjLS44Ny0xLjQ2IDguMDUtOC4yMiA4LjU1LTExLjAxLjM0LTEuOS0uMjQtMi44NS0xLjMxLTIuODVaIiAvPjxwYXRoIGZpbGw9IiNGRkQyMUUiIGQ9Ik01Ni4zMyA3Ni42OWMtMi43NS00LjA0LTIuNTYtNy4wNyAxLjIyLTEwLjg0IDMuNzctMy43NyA1Ljk3LTkuMyA1Ljk3LTkuM3MuODItMy4yIDIuNy0yLjljMS44Ni4zIDMuMjMgNS4wOC0uNjggOC4wMS0zLjkyIDIuOTMuNzggNC45MiAyLjI4IDIuMTcgMS41MS0yLjc1IDUuNjMtOS44MiA3Ljc2LTExLjE4IDIuMTMtMS4zNSAzLjY0LS42IDMuMTMgMi4yLS41IDIuNzktOS40MiA5LjU1LTguNTUgMTEgLjg2IDEuNDcgMy45Mi0xLjcxIDMuOTItMS43MXM5LjU4LTguNzEgMTEuNjYtNi40NGMyLjA4IDIuMjctMS41OCA0LjE3LTYuOCA3LjMzLTUuMjMgMy4xNi01LjYzIDQtNC45IDUuMi43NSAxLjIgMTIuMjgtOC41MyAxMy4zNi00LjQgMS4wOCA0LjExLTExLjc2IDUuMy0xMC45NyA4LjE1LjggMi44NSA5LjA1LTUuMzggMTAuNzQtMi4xOCAxLjY5IDMuMjEtMTEuNjUgNi45OC0xMS43NiA3LjAxLTQuMzEgMS4xMi0xNS4yNiAzLjQ5LTE5LjA4LTIuMTJaIiAvPjwvc3ZnPg%3D%3D)](https://huggingface.co/nyamkhuu/K2-Horizon-3.7B-MLE-grep-lora64)
[![Report: docs/REPORT.md](https://img.shields.io/badge/Report-docs%2FREPORT.md-0969DA?logo=markdown&logoColor=white)](docs/REPORT.md)
[![Code license: MIT](https://img.shields.io/badge/Code-MIT-2EA44F)](LICENSE)

**Dataset:** 18,295 code-search tasks mined from merged pull requests, with answer keys. **Model:** the trained LoRA
adapter for `IFM/K2-Horizon-3.7B` (step 90). **Report:** the method, every result and the limits.

Large coding models are billed by the token, and a coding agent can spend many of its tokens finding its way around a
codebase: search after search, file after file, most of it read once and thrown away. The idea behind this project is
to hand that exploration to a small model trained only for it. The large model asks *where in this repository does X
happen?* The small model searches the code with `grep`, lists files with `glob` and `ls`, opens them with `read`, and
reports back a few files and line ranges. The large model reads only those.

The plan only works if a miss is cheap. When the small model can't find the code, it should say "not found" and let
the large model search on its own, which costs some time and the small model's cheap tokens, but nothing worse. That
is why the dataset includes questions with no answer: to teach the small model to say so. The expensive failure is a
confident wrong answer, because the large model may act on it. Out of the box, a small model is bad at this job: it
wanders off and often runs out of turns before it answers.

MLE-grep trains a 3.7-billion-parameter model to do this job better, using questions built from real pull requests. On
2,530 questions from 6 repositories it never saw during training, its average score rose from **0.34 to 0.41** (on a
0-to-1 scale where higher is better), and it stopped and reported back **96%** of the time instead of 82%. It named at
least one right file on 72% of the questions, up from 63%. On general tests of math, knowledge, instruction following
and coding, there was no measurable change. It is still well short of a commercial model run on the same questions,
which scored 0.51.

![Before and after scores for each of the 6 test repositories. The trained model scores higher in every one, by 0.05 to 0.07.](docs/figures/per_repo_score.png)

*Each row is one test repository: the gray dot is the model before training, the blue dot after. Every
repository improves, by 0.05 to 0.07.*

This page is the short version. The [technical report](docs/REPORT.md) has the details: how the dataset was
built, the reward formula, the training recipe, results broken down by language, question style and agent format,
and an error analysis.

## The idea: grade the search against what a real pull request changed

Every merged pull request is a small, checkable fact: someone needed to change a behaviour, and these are the lines they
changed. The dataset turns 18,295 merged pull requests from 42 open-source ML and LLM-serving repositories into search
questions. The answer key for each question is the code the pull request changed, as it looked just before the change.

The model gets a question and a read-only copy of the repository. It can search (`grep`), list files (`glob`, `ls`) and
open them (`read`) for up to 15 **turns** (one turn is one reply from the model, which can make several tool calls at
once, and training used 8 to 12). Then it submits files and line ranges, or **abstains**: says the code isn't there.
Each attempt is graded against the answer key, and training pushes the model toward better grades.

## One question: the untrained model wanders, the trained one goes to the right file

Here is one real question from the test set, from [LMCache](https://github.com/LMCache/LMCache), a caching library for
LLM serving. The answer key is the two source files its pull request changed: `ext_server_module.py` and
`transport/base.py` (its test and doc changes are left out of every answer key). Both runs come from
`results/{k2_base,k2_step90}/paired_24x7.json` (task `LMCache__LMCache-5803`, `pi` format).

> Trace how server-module plugin calls are dispatched for a specific client. Find where execution can preserve
> ordering with that client's store and retrieve operations.

![Turn-by-turn strip of both runs. Before training, the model opens only unrelated files and runs out of turns. After training, it opens an answer file on turn 2 and submits on turn 15.](docs/figures/example_timeline.png)

| Turn | Before training | After training |
|---|---|---|
| 1 | lists the root folder, then every `.py` file | searches for `server-module` |
| 2 | searches for `plugin` | opens `ext_server_module.py` ✓ |
| 3-5 | searches for `dispatch`, opens files in `cache_controller/` and the vLLM integration | reads further into `ext_server_module.py` |
| 6-14 | opens lookup clients, `manager.py`, `plugin/`, more of `cache_controller/` | opens `transport/base.py` ✓, then the worker pool, request handler and transport code |
| 15 | still reading, and the turns run out with no answer | submits 4 line ranges in 3 files |
| Score | 0 | 0.47 |

The untrained model took the general word "plugin" and followed it into the wrong part of the code. The trained
model searched for the exact term in the question and opened the right file on its second turn.

The trained answer isn't perfect. It named `ext_server_module.py` but left out `transport/base.py`, which it had
read. Its line ranges only partly matched the changed lines (line F1 0.22, defined below). Its other two files
are related code the pull request didn't change, which the grader counts as neither right nor wrong. That is why
it scored 0.47 rather than 1.

This question was picked because the difference is large, not because it's typical. The same question was also run in 6
other agent formats and once more in the full test. The trained model answered all 8 times and scored 0.25 to 0.59. The
untrained model scored 0 in 5 of those 8 runs, though in one format (`opencode`) it beat the trained model, 0.52 to
0.41.

## How it works: a practice exam with an answer key

Think of training as a practice exam. The pull requests write the questions and the answer key, a sandbox hands
the model its search tools, a grader marks each attempt, and the model studies its own graded attempts. Don't worry
about the details yet. Here is each piece, using the LMCache question.

![The training loop. A merged pull request from one of 36 training repositories becomes a question whose answer key is the code the PR changed. The model searches a read-only checkout with grep, glob, ls and read for 8 to 12 turns, then answers with files and lines or says not found. Each answer is graded against the key, 8 tries per question, and the small LoRA add-on learns from the better tries before the next search.](docs/figures/how_it_works.svg)

**The questions.** For each pull request, a language model wrote questions in several styles: a bug report, a feature
plan, a hand-off note from another agent, a terse IDE-style query. The LMCache question above is the hand-off style. The
6 test repositories (LMCache, NIXL, tokenizers, scikit-learn, SGLang and AIBrix) were kept out of training entirely. A
stronger model also tried about half of the training questions, and the ones whose answer key looked wrong were dropped
or repaired.

**The sandbox.** Each attempt runs against a fresh checkout of the repository at the commit before the pull
request, so the answer can't leak from the future. The tools are read-only. Real coding agents name and describe
their tools differently, so training rotates through 7 **formats**: the tool names and instructions of common
coding agents. The LMCache run above used the `pi` format.

**The grade.** The score averages three parts: did the model name the right files (finding all of them counts more than
avoiding extras), did its line ranges cover the changed lines, and how much of the changed code it read (half credit for
reading it, full credit for reading it and naming it). Lines it never opened don't count. When an answer misses
completely, it still gets a little credit for having read the right file. Related files the pull request didn't change
count as neither right nor wrong. On questions where the code doesn't exist, a "not found" after a real search scores
1/3. The before-training LMCache run scored 0 because it never submitted.

**The studying.** This is reinforcement learning: the model tries each question 8 times, and the training nudges it
toward the attempts that scored better than its other attempts at the same question. Training doesn't change the whole
model, only a small add-on (a LoRA adapter) trained on top of it. The questions get harder over time. For the first 25
training steps the answerable questions are all easy, then medium ones are mixed in, then hard ones. One question in ten
has no answer, so the model also practises saying "not found".

The model is [`IFM/K2-Horizon-3.7B`](https://huggingface.co/IFM/K2-Horizon-3.7B). It was trained for 90 steps on one 96
GB GPU, at 16 questions per step.

## It searches better, and its general skills hold

### It finds the right code more often, in every repository it never saw

On all 2,530 test questions, in the `pi` format with 15 turns:

| | Before | After | Change |
|---|---:|---:|---:|
| Score (0 to 1) | 0.343 | 0.407 | +0.065 |
| Right files (file F1) | 0.411 | 0.480 | +0.069 |
| Right lines (line F1) | 0.186 | 0.238 | +0.052 |

*F1 is a 0-to-1 balance between naming only right files (or lines) and finding all of them.*

The two models were compared question by question. Even at the low end of the 95% error margin, the score gain is
+0.053. All 6 repositories improve, from +0.05 (LMCache) to +0.07 (SGLang), as the chart at the top shows.

### It finishes its search

![How each test episode ended, before and after training, with 5 and 15 turns. After training, almost no episode runs out of turns, and more name a right file, but false not-found answers rise to 4% with 15 turns and 11% with 5 turns.](docs/figures/episode_endings.png)

| | Before | After |
|---|---:|---:|
| Ends with an answer or "not found", 15 turns | 82.1% | 96.1% |
| Ends with an answer or "not found", 5 turns (500 questions) | 51.6% | 97.6% |
| Says "not found" when the code really is missing (64 questions) | 29.7% | 43.8% |
| Says "not found" when the code is there (false alarm) | 1.0% | 4.0% |

For a hand-off, the endings in the chart mean different things. A right file saves the large model its own
search. "Not found" and running out of turns send it back to search itself, which wastes the small model's attempt
but misleads no one. Naming only wrong files is the costly case, because the large model may follow them. On the
2,530 test questions with 15 turns, training moved these from 63% / 18% / 19% (right / wrong / back to search) to
72% / 21% / 8%.

Much of the gain likely comes from this: the trained model stops searching and reports. With only 5 turns, the share of
finished searches nearly doubles and the score rises from 0.14 to 0.25. The cost is more false "not found" answers: up
from 1% to 4% of test questions with 15 turns, and from 2% to 11% with 5 turns.

### It improved early, then leveled off

![Two panels over training steps 0-120. Top: training reward per step, which rises within each curriculum phase and drops when harder questions are added. Bottom: validation score on 98 fixed questions, 0.162 before training, 0.256 at step 10, about 0.30 from step 50 on, and 0.311 at step 90, the released step.](docs/figures/training_curve.png)

On a fixed set of 98 validation questions, the score went from 0.16 to 0.26 in the first 10 training steps and reached
about 0.30 by step 50. After that it stayed flat: step 90, the released one, scored 0.31, within noise of steps 80, 110
and 120. Part of the first jump may be a measurement change, since the step-0 run used a lower-precision cache. The
training episodes show the same early change as the test: the share that ended without any answer fell from 29% in the
first 5 steps to 2% over steps 41-59.

### It kept its general skills, as far as measured

![Accuracy on four general tests before and after training. Changes range from -1.8 to +2.5 points, and none is statistically significant.](docs/figures/capability.png)

<details>
<summary>The numbers</summary>

| Test | Questions | Before | After |
|---|---:|---:|---:|
| GSM8K (grade-school math) | 400 | 96.0% | 96.0% |
| MMLU (general knowledge) | 400 | 81.5% | 82.0% |
| IFEval (following instructions) | 200 | 83.5% | 86.0% |
| HumanEval (writing code) | 164 | 92.1% | 90.2% |
| All | 1,164 | 88.3% | 88.7% |

</details>

None of these changes is statistically significant: overall the change is +0.3 points, with a 95% error margin of
−1.1 to +1.8. So the result is "no measurable change", not proof that nothing changed. The HumanEval drop of 1.8
points is within noise for 164 questions.

## How the project got here: a model switch, a broken run and five rewards

**The project started with a different model.** The first four days went to Google's
[`gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it), picked after a small shootout of models up to 5B
parameters. The recipes tried were plain RL, distillation from a stronger model followed by RL, and the final recipe.
The best Gemma model reached file F1 0.41. The final recipe, run from untrained Gemma, barely moved its score: about 79%
of its attempts scored exactly zero, so there was almost nothing to learn from. Untrained Gemma rarely even opened the
code that answered the question (14% of answer spans, against 34% for untrained K2). The project switched to
K2-Horizon-3.7B. Before any training it already beat every trained Gemma model:

![Average reward on the 2,530 test questions, all scored with the training reward: Gemma untrained 0.187, Gemma distilled + RL 0.225, Gemma RL full fine-tune 0.267, K2 untrained 0.343, K2 trained 0.407.](docs/figures/model_switch.png)

**The K2 run broke around step 15.** To go faster, the run had the KL penalty turned off and a higher learning rate, and
the sampler used an 8-bit (fp8) cache. Around step 15 the model started writing gibberish in its reasoning, then
invented tool names, and by steps 22-26 a fifth to a third of its attempts never answered. Part of the problem was
numerical: the program that samples answers and the program that trains compute slightly different probabilities for the
same words, and the 8-bit cache made that gap bigger. The run went back to step 10 with four changes at once: a 16-bit
cache, a correction for the remaining gap, the KL penalty back on, and a lower learning rate with full-precision
optimizer state. The run was stable after that, but since everything changed together, it is unknown which fix mattered
most. Two later breaks had other causes (sampling too randomly, and a cap that cut long reasoning off mid-thought). The
[report](docs/REPORT.md#113-the-k2-run-broke-after-step-10-and-how-it-was-repaired) has all three.

![Four panels over training steps 1-28. On the first try, reward and file F1 fall after step 15, up to a third of episodes never submit, and calls to tools that don't exist climb to 37 per 128 episodes, while the restart from step 10 stays steady.](docs/figures/k2_collapse.png)

**The reward took five tries.** The second reward stacked penalties and bonuses: for confidence, wrong files, unread
files, duplicate calls. The model learned that saying "not found", or naming one safe file, was the best bet. It
abstained on 13% of questions that had an answer, 78 times after reading the answer. So a checker was built that
rescores saved transcripts of six models, three of them strong commercial ones, under any proposed reward, in seconds. A
reward passed only if it ranked the stronger searchers higher, by repository and question type and on three separate
data splits, kept abstention from beating a real partial find, and passed a list of hand-built cases (finding both
answer files beats finding one, and abstaining on an unanswerable question beats guessing). Its first settings ranked
the best commercial model below untrained Gemma. The rules that survived are simple: the mean of three scores, plus hard
rules in the sandbox (read before you submit, at most 6 files). The last change gave partial credit for reading the
right code, so a weak model gets something to learn from. The [report](docs/REPORT.md#114-how-the-reward-changed) has
the details, and [docs/REWARD_EXPERIMENTS.md](docs/REWARD_EXPERIMENTS.md) logs every reward tried.

![Mean reward of six models under three rewards. The first calibrated settings put gpt-6.2-sol, the strongest searcher, last, the softened version put it fourth, and the final reward ranks all six from strongest to weakest.](docs/figures/reward_ranking.png)

*The same saved test transcripts scored three ways: the commercial models with 5 turns, the Gemma models with 15.
The final panel uses the strict `stage3_simple` reward, so its numbers sit below the `stage3_dense` scores on the
rest of this page (for example `gpt-6-luna` 0.51 with 15 turns).*

## What it still gets wrong

- **It is well behind a commercial model.** On the same 2,530 questions with 15 turns, `gpt-6-luna` scored 0.51 against
  this model's 0.41. That number comes from an earlier run and is not in the published results.
- **Lines are hard.** Line F1 is 0.24: even when it finds the right file, its line ranges match the changed lines
  poorly.
- **It still names wrong files with confidence.** In 20.6% of test questions it confidently named only files that earned
  no credit, slightly more than before training (18.5%). In a hand-off this is the expensive failure: the large model
  has to notice and search again. In 3.9% it ran out of turns, and in 11.3% at least one of its tool calls was
  malformed.
- **One agent format got worse.** On a 24-question sample run in each of the 7 formats, six improve but the `hermes`
  format drops from 0.42 to 0.37. The sample is small, and the cause is unknown.
- **It says "not found" too rarely when it should.** It abstains on 44% of questions with no answer and guesses on the
  rest, so a large model relying on it would be sent to code that doesn't do what it asked. The best commercial models
  tested abstain on about 80%.
- **The savings are not measured.** Everything here measures the search itself. It has not been run inside an agent with
  a large model, so there are no numbers yet for tokens, money or time saved, or for how often the large model would
  have to redo the search.
- **This is one training run, and not a clean one.** The 90 steps ran in 5 resumed segments, and settings changed
  between them (learning rate, KL penalty, loss, sampling, memory). The committed config is the recipe, not a replay of
  that run. See [Training history](docs/RESULTS.md#training-history).
- **More training did not help, and part of the training record is rebuilt.** Training on to step 120, including a rerun
  with a stronger KL penalty, did not beat step 90, and malformed tool calls went up: 0.22 per episode over steps
  101-120, against 0.10-0.15 in 5- to 10-step averages before step 90. The per-step numbers for steps 1-70 come from
  tables printed during the run, not from saved log files. The [report](docs/REPORT.md#6-training) says how they were
  checked.
- **The evaluation setup changed mid-run.** The trained model's full test finished on different server settings after
  the first ones ran out of memory, and none of the numbers above has been rerun with the published
  `scripts/evaluate.py`. Expect a rerun to give somewhat different numbers.

## Try it yourself

- **Dataset:** [`nyamkhuu/MLE-grep`](https://huggingface.co/datasets/nyamkhuu/MLE-grep), the 18,295 questions with
  answer keys (Apache-2.0).
- **Model:**
  [`nyamkhuu/K2-Horizon-3.7B-MLE-grep-lora64`](https://huggingface.co/nyamkhuu/K2-Horizon-3.7B-MLE-grep-lora64), the
  step-90 adapter (271 MB). Its model card shows how to load it with PEFT or merge it for SGLang.
- **Technical report:** [docs/REPORT.md](docs/REPORT.md), with the method, every result and the limits.
- **Generated result tables and training history:** [docs/RESULTS.md](docs/RESULTS.md).
- **Every reward tried, and why each was replaced:** [docs/REWARD_EXPERIMENTS.md](docs/REWARD_EXPERIMENTS.md).
- **Check the numbers** without a GPU. This downloads the published evaluation outputs and rebuilds every results table
  above, with the error margins:

```bash
uv sync --extra eval --extra dev
uv run scripts/download.py --groups results
uv run scripts/report.py --base results/k2_base --model results/k2_step90
```

The rest of this page is the reference for rebuilding everything: the data, the training and the evaluation.

---

## Appendix: rebuild it

This repository has everything needed to rebuild the result:

- **Dataset**: 18,295 tasks mined from merged pull requests in 42 ML and LLM-inference repositories. The ground
  truth is the code each PR changed, at the commit before it. The test split holds 6 repositories never seen in
  training.
- **Environment** (`src/mle_grep_env`): tools, 7 agent harness formats (tool names and prompts of common coding
  agents), sandboxed git checkouts and the reward.
- **Training** (`configs/train`): veRL DAPO with LoRA r=64 and a 3-phase difficulty curriculum. The SGLang parsers
  read the model's tool calls and reasoning, the same ones used to serve it.
- **Evaluation**: the held-out test set, unanswerable and partial-answer sets, and a general capability check.

Summary of the reported run (`IFM/K2-Horizon-3.7B` + LoRA r=64, step 90, all 2,530 held-out test tasks):

| Model | Reward (`stage3_dense`) | File F1 | Line F1 | Submits | Capability (n=1,164) |
|---|---:|---:|---:|---:|---:|
| K2-Horizon-3.7B | 0.343 | 0.411 | 0.186 | 82.1% | 88.3% |
| + MLE-grep RL, step 90 | **0.407** | **0.480** | **0.238** | **96.1%** | 88.7% |
| Difference, 95% CI | +0.065 [+0.053, +0.076] | +0.069 | +0.052 | +14.0 pp | +0.3 pp (p = 0.73) |

### Install

Nothing gets installed as a package. The scripts in `scripts/` are run directly and find the code in `src/` on
their own. The data scripts and `report.py` run on any machine with Python 3.12+, [uv](https://docs.astral.sh/uv/),
git and [ripgrep](https://github.com/BurntSushi/ripgrep). This installs their dependencies into `.venv`:

```bash
uv sync --extra eval --extra dev
```

`train.py`, `merge_lora.py` and `evaluate.py` need one NVIDIA GPU (the reported run used a 96 GB RTX PRO 6000
Blackwell) and a CUDA 13 driver. This creates `.venv-gpu` with the reported run's pins (torch 2.14.1, SGLang
0.5.23, veRL 0.9.1) and patches veRL:

```bash
scripts/setup_gpu_env.sh
```

### Pipeline

The scripts below run in this order. Each reads the files the one before it wrote under `data/` and can be rerun
on its own. `build_dataset.py`, `rollouts.py`, `denoise.py` and the unanswerable-task generators call LLMs, so their
outputs change from run to run. The files the reported run used are published, and `download.py` puts them where
every script expects them, so you can start anywhere.

| Script | Does | Needs |
|---|---|---|
| `download.py` | Download the dataset, the frozen outputs of `rollouts.py` to `build_rl_dataset.py` and the reported eval results | |
| `clone_repos.py` | Bare clones of the repositories in `configs/data/repos.yaml` into `data/repos/` | ~12 GB disk |
| `build_dataset.py` | Rebuild the dataset from GitHub: PRs, ground-truth spans, query paraphrases, splits | `gh` CLI, LLM |
| `rollouts.py` | Roll out a teacher model on the training tasks, then a reference model | LLM |
| `denoise.py` | Audit ground-truth labels against the teacher's rollouts, then drop or repair noisy tasks | LLM |
| `difficulty_tiers.py` | Easy / medium / hard tier per task from the reference model's score | |
| `build_rl_dataset.py` | Training and validation Parquet for veRL, with unanswerable tasks mixed in | |
| `train.py` | RL training | GPU |
| `merge_lora.py` | Merge a LoRA checkpoint into a standalone model | GPU env (torch) |
| `evaluate.py` | Serve a model with SGLang and run all evaluation suites | GPU |
| `report.py` | Compare a trained model with its base model: tables, paired bootstrap CIs, McNemar tests | |

Each script lists its options with `--help` and explains itself in its header. The scripts that call LLMs use any
OpenAI-compatible endpoint, set with `OPENAI_BASE_URL` and `OPENAI_API_KEY`. The reported run used `gpt-6.2-sol` as
the teacher and auditor and `gpt-6-luna` as the reference model and paraphraser.

Inputs that come from separate scripts in `scripts/data/`:

- `data/unanswerable/`: unanswerable tasks (the asked-for code does not exist) at increasing difficulty:
  `unanswerable_l12.py` (missing flags, classes, algorithms), `unanswerable_l3.py` (every named symbol exists, but
  not the asked-for behaviour), `unanswerable_l4_l5.py` (code added only by a later PR, stubs, broken call
  chains, and questions where one of two asked-for features exists). The `*_test.jsonl` files feed
  `data/eval/unans_64.jsonl` and `partial_18.jsonl`.
- `data/eval/val_100.parquet`: the validation subset used during training (`build_val_100.py`), chosen with the
  teacher's validation rollouts (`scripts/eval/agent_eval.py` on the validation split, `pi` harness, 5 turns).

### Common runs

Train and evaluate from the published data:

```bash
uv run scripts/download.py                  # dataset + the frozen LLM outputs
uv run scripts/clone_repos.py
source .venv-gpu/bin/activate
python scripts/train.py smoke               # one short step to check the setup
python scripts/train.py train               # 90 steps, resumes automatically
python scripts/merge_lora.py --output-dir models/step90 \
    --steps checkpoints/k2-horizon-3p7b-lora64-stage3/global_step_90
python scripts/evaluate.py IFM/K2-Horizon-3.7B k2_base
python scripts/evaluate.py models/step90 k2_step90
python scripts/report.py --base results/k2_base --model results/k2_step90
```

To skip training, merge the published adapter into a standalone model as its model card shows, then evaluate it:

```bash
python scripts/evaluate.py <merged model dir> k2_step90
```

`scripts/tools/export_lora_adapter.py` exports a PEFT adapter like it from your own training checkpoint.

The figures in this page and in the report are drawn from the published results and pipeline files:

```bash
uv run --with matplotlib --with pyarrow scripts/tools/make_figures.py
```

The two training-curve figures are drawn from the run's own training logs, which are not published, so the script skips
them.

### Data layout

| Path | Holds | Written by |
|---|---|---|
| `data/repos/` | bare git clones | `clone_repos.py` |
| `data/dataset/{train,validation,test}.parquet` | the MLE-grep dataset | `build_dataset.py`, or download |
| `data/rollouts/teacher_train.jsonl` | teacher rollouts on training tasks | `rollouts.py` |
| `data/rollouts/reference_train.jsonl` | reference-model submissions | `rollouts.py` |
| `data/rollouts/teacher_validation.jsonl` | teacher rollouts on the validation split | `rollouts.py` |
| `data/denoised/` | label audit and its result: `audit.jsonl`, `train.parquet`, `drop_ids.json` | `denoise.py` |
| `data/tiers.jsonl` | difficulty tier per training task | `difficulty_tiers.py` |
| `data/unanswerable/*.jsonl` | unanswerable and partial-answer tasks | `scripts/data/` |
| `data/eval/` | validation subset and test sets: `val_100.parquet`, `unans_64.jsonl`, `partial_18.jsonl` | `scripts/data/` |
| `data/rl/{train,val}.parquet` | veRL inputs | `build_rl_dataset.py` |
| `checkpoints/<experiment>/` | training checkpoints and rollout logs | `train.py` |
| `results/<tag>/` | evaluation outputs | `evaluate.py` |

### Changing the setup

- **Your own repositories.** Add them to `configs/data/repos.yaml` and run the scripts from `clone_repos.py` to
  `build_rl_dataset.py`. `test_repos` in the same file lists the repositories held out for testing.
- **Another model.** Copy `configs/train/k2_horizon_3p7b_lora64.yaml` and change the model path, LoRA target modules,
  chat template and the `mle_grep` parser names. Any model SGLang has tool-call and reasoning parsers for works. Run it
  with `python scripts/train.py train --config <copy name>`. The config header lists the hardware settings to scale down
  for smaller GPUs.
- **Another curriculum.** Edit `trainer.v1.sampler.sampler_kwargs.curriculum` in the config: `tiers` sets the difficulty
  thresholds (read by `difficulty_tiers.py`), `phases` the tier mix per step range (read by the trainer).
- **Another reward.** `src/mle_grep_env/reward.py` has the presets. Set `mle_grep.reward_preset` in the config to pick
  one.

### Tests

```bash
uv run pytest
uv run --with ruff ruff check src scripts tests
```

## License

Code: MIT ([LICENSE](LICENSE)). The dataset is released under Apache-2.0 on its Hugging Face page.
