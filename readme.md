# U.S. Flight Delay Analysis
Sean Morrison

## Introduction

Flight delays affect millions of travelers each year, and they cost
airlines and passengers time and money. Understanding when and where
delays happen can help travelers plan better and help airlines find
where their operations are the weakest.

For this project, I will analyze a sample of 500,000 U.S. domestic
flights from January 2025 through August 2026. I will examine how late
arrivals and cancellations changed over time, which airlines arrive late
most often, which airports have the worst departure delays and how
delays vary by day of the week and time of day.

The goal of this project is to find and analyze the patterns behind
flight delays that a traveler could actually use when booking a flight.

## Loading in Packages

``` python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```

## Loading in Data

The project uses three files, `flights_sample.csv`,`airports.csv` and
`airlines.csv`.

``` python
flights = pd.read_csv('~/Downloads/archive/flights_sample.csv')
airports = pd.read_csv('~/Downloads/archive/airports.csv')
airlines = pd.read_csv('~/Downloads/archive/airlines.csv')
```

``` python
flights.head()
flights.describe()
flights.columns
```

    Index(['flight_date', 'year', 'month', 'day_of_week', 'airline_code',
           'airline', 'tail_number', 'flight_number', 'origin', 'origin_city',
           'origin_state', 'dest', 'dest_city', 'dest_state', 'sched_dep_time',
           'dep_time', 'dep_delay', 'dep_del15', 'dep_time_block', 'taxi_out',
           'wheels_off', 'wheels_on', 'taxi_in', 'sched_arr_time', 'arr_time',
           'arr_delay', 'arr_del15', 'cancelled', 'cancellation_code',
           'cancellation_reason', 'diverted', 'sched_elapsed_time',
           'actual_elapsed_time', 'air_time', 'distance', 'carrier_delay',
           'weather_delay', 'nas_delay', 'security_delay', 'late_aircraft_delay'],
          dtype='str')

``` python
flights['airline'].value_counts()
flights['cancelled'].value_counts()
```

    cancelled
    0    491116
    1      8884
    Name: count, dtype: int64

``` python
print('Rows', 'columns:', flights.shape)
print('Duplicate rows:', flights.duplicated().sum())

flights.isnull().sum()
```

    Rows columns: (500000, 40)
    Duplicate rows: 0

    flight_date                 0
    year                        0
    month                       0
    day_of_week                 0
    airline_code                0
    airline                     0
    tail_number              1162
    flight_number               0
    origin                      0
    origin_city                 0
    origin_state                0
    dest                        0
    dest_city                   0
    dest_state                  0
    sched_dep_time              0
    dep_time                 8486
    dep_delay                8520
    dep_del15                8520
    dep_time_block              0
    taxi_out                 8813
    wheels_off               8813
    wheels_on                9070
    taxi_in                  9070
    sched_arr_time              0
    arr_time                 9070
    arr_delay               10364
    arr_del15               10364
    cancelled                   0
    cancellation_code      491116
    cancellation_reason    491116
    diverted                    0
    sched_elapsed_time          0
    actual_elapsed_time     10364
    air_time                10364
    distance                    0
    carrier_delay          388296
    weather_delay          388296
    nas_delay              388296
    security_delay         388296
    late_aircraft_delay    388296
    dtype: int64

The flights dataset contains 500,000 observations and 40 variables. Each
observation is one scheduled flight, and the variables describe the
airline, the origin and destination, scheduled and actual times, delays,
cancellations, and the causes of delay.

Several columns have missing values, but they are missing for a reason.
For example, Cancelled flights have no departure time, arrival time or
delay.

## Cleaning the Data

The flight date was read in as text, so I converted it to a datetime.

``` python
flights['flight_date'].dtype

flights['flight_date'] = pd.to_datetime(flights['flight_date'])

flights['flight_date'].info()
```

    <class 'pandas.Series'>
    RangeIndex: 500000 entries, 0 to 499999
    Series name: flight_date
    Non-Null Count   Dtype         
    --------------   -----         
    500000 non-null  datetime64[us]
    dtypes: datetime64[us](1)
    memory usage: 3.8 MB

Next, I renamed the airport code column to `airports` to `origin` so
that it matches the column in `flights`. Then I used a left join to
bring the airport names and types onto each flight, since the flights is
my main focus.

``` python
airports = airports.rename(columns={'iata_code': 'origin'})

data = pd.merge(
    left = flights,
    right = airports[['origin', 'airport_name', 'airport_type']],
    on = 'origin',
    how = 'left'
)

if len(data) == len(flights):
    print("The number of rows matches.")
else:
    print("The number of rows does not match.")

data.head()
```

    The number of rows matches.

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | flight_date | year | month | day_of_week | airline_code | airline | tail_number | flight_number | origin | origin_city | ... | actual_elapsed_time | air_time | distance | carrier_delay | weather_delay | nas_delay | security_delay | late_aircraft_delay | airport_name | airport_type |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | 2025-01-01 | 2025 | 1 | 3 | AA | American Airlines | N960NN | 2158 | SMF | Sacramento, CA | ... | 221.0 | 202.0 | 1781 | NaN | NaN | NaN | NaN | NaN | Sacramento International Airport | large_airport |
| 1 | 2025-01-01 | 2025 | 1 | 3 | B6 | JetBlue Airways | N3145J | 98 | DEN | Denver, CO | ... | 215.0 | 180.0 | 1626 | 0.0 | 0.0 | 0.0 | 0.0 | 96.0 | Denver International Airport | large_airport |
| 2 | 2025-01-01 | 2025 | 1 | 3 | AS | Alaska Airlines | N973AK | 84 | ANC | Anchorage, AK | ... | 192.0 | 176.0 | 1448 | NaN | NaN | NaN | NaN | NaN | Ted Stevens Anchorage International Airport | large_airport |
| 3 | 2025-01-01 | 2025 | 1 | 3 | AS | Alaska Airlines | N296AK | 704 | SEA | Seattle, WA | ... | 128.0 | 110.0 | 867 | NaN | NaN | NaN | NaN | NaN | Seattle–Tacoma International Airport | large_airport |
| 4 | 2025-01-01 | 2025 | 1 | 3 | B6 | JetBlue Airways | N955JB | 2169 | BOS | Boston, MA | ... | 204.0 | 184.0 | 1237 | NaN | NaN | NaN | NaN | NaN | Boston Logan International Airport | large_airport |

<p>5 rows × 42 columns</p>
</div>

``` python
cause_cols = ['carrier_delay', 'weather_delay', 'nas_delay', 'security_delay', 'late_aircraft_delay']

data = data.drop(columns=['cancellation_code', 'cancellation_reason'])

data[cause_cols] = data[cause_cols].fillna(0)

data['year_month'] = data['flight_date'].dt.to_period('M')
data['weekday'] = data['flight_date'].dt.day_name()

data['sched_hour'] = data['sched_dep_time'] // 100

data['airline'] = data['airline'].str.replace('Airlines', '')
data['airline'] = data['airline'].str.replace('Air Lines', '')
data['airline'] = data['airline'].str.replace('Airways', '')
data['airline'] = data['airline'].str.replace('Air', '')

data['airline'].value_counts()
```

    airline
    Southwest     98647
    Delta         73308
    American      70044
    SkyWest       60597
    United        57776
    Republic      25227
    Envoy         22030
    Alaska        20280
    PSA           17418
    JetBlue       16935
    Frontier      14749
    Spirit        10316
    Allegiant      9244
    Hawaiian       3429
    Name: count, dtype: int64

## I shortened the airline names

``` python
completed_trips = data[(data['cancelled'] ==0) & (data['diverted'] == 0)]

completed_trips = completed_trips.dropna(subset=['dep_delay', 'arr_delay', 'arr_del15']).copy()

print('All flights:', len(data))
print('Completed flights:', len(completed_trips))
```

    All flights: 500000
    Completed flights: 489636

I cleaned the data to prepare it for the research questions. First, I
converted the flight date to a datetime and joined the airport
information onto each flight by matching on the origin code. I confirmed
that the row count did not change after the join. Next, I dropped the
cancellation code and reason columns because they are almost entirely
empty.

I also created three new columns from existing ones The year-month and
weekday come from the flight date using `.dt`. The scheduled hour comes
from the scheduled departure time, which is stored as a number like 1745
for 5:45 PM, so dividing by 100 and dropping the remainder gives the
hour. I also used `str.replace()` to strip endings like “Airlines” and
“Airways” from the airline names, so that “Southwest Airlines” becomes
“Southwest” and fits on the charts.

Finally, I made a second DataFrame called `completed` that leaves out
cancelled and diverted flights and any flight missing its delay values.
Delay questions only make sense for flights that finished their trip, so
I use `completed_trip` for delay questions and the full `data` for
cancellation questions.

## Question 1: How have late arrivals and cancellations changed over time?

I started by summarizing the completed flights by month, and then I
summarized cancellations by month using all flights. I merged the two
summaries together on the month.

``` python
monthly_flights = completed_trips.groupby('year_month').agg({'arr_del15': ['count', 'mean']}).reset_index()
monthly_flights.columns = ['year_month', 'flights', 'late_rate']

cancel_monthly_flights = data.groupby('year_month').agg({'cancelled': 'mean'}).reset_index()
cancel_monthly_flights.columns = ['year_month', 'cancel_rate']

monthly_flights = pd.merge(
    left = monthly_flights,
    right = cancel_monthly_flights,
    on = 'year_month',
    how = 'left'
)

monthly_flights['late_rate'] = monthly_flights['late_rate'] * 100
monthly_flights['cancel_rate'] = monthly_flights['cancel_rate'] * 100
monthly_flights['year_month'] = monthly_flights['year_month'].dt.to_timestamp()

monthly_flights.round({'late_rate': 1, 'cancel_rate': 1})
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | year_month | flights | late_rate | cancel_rate |
|-----|------------|---------|-----------|-------------|
| 0   | 2025-01-01 | 22745   | 19.0      | 3.2         |
| 1   | 2025-02-01 | 21143   | 20.6      | 1.5         |
| 2   | 2025-03-01 | 25029   | 19.3      | 1.1         |
| 3   | 2025-04-01 | 24993   | 19.4      | 0.9         |
| 4   | 2025-05-01 | 25387   | 23.6      | 1.1         |
| 5   | 2025-06-01 | 25765   | 28.6      | 1.5         |
| 6   | 2025-07-01 | 26096   | 28.8      | 2.3         |
| 7   | 2025-08-01 | 25127   | 22.5      | 1.2         |
| 8   | 2025-09-01 | 23750   | 16.7      | 0.6         |
| 9   | 2025-10-01 | 25488   | 20.4      | 0.5         |
| 10  | 2025-11-01 | 23930   | 20.6      | 2.4         |
| 11  | 2025-12-01 | 24295   | 27.3      | 1.6         |
| 12  | 2026-01-01 | 21979   | 20.9      | 4.6         |
| 13  | 2026-02-01 | 21353   | 19.6      | 2.3         |
| 14  | 2026-03-01 | 25189   | 24.4      | 3.0         |
| 15  | 2026-04-01 | 25243   | 20.5      | 0.9         |
| 16  | 2026-05-01 | 25600   | 21.3      | 0.9         |
| 17  | 2026-06-01 | 25623   | 25.7      | 1.7         |
| 18  | 2026-07-01 | 25683   | 28.3      | 2.7         |
| 19  | 2026-08-01 | 25218   | 26.5      | 1.9         |

</div>

Next I used `idxmax()` and `idxmin()` to pull out the highest and lowest
months.

``` python
monthly_flights.loc[monthly_flights['late_rate'].idxmax()]
monthly_flights.loc[monthly_flights['late_rate'].idxmin()]
monthly_flights.loc[monthly_flights['cancel_rate'].idxmax()]
```

    year_month     2026-01-01 00:00:00
    flights                      21979
    late_rate                20.879021
    cancel_rate               4.640492
    Name: 12, dtype: object

``` python
fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

measures = ['late_rate', 'cancel_rate']
titles = ['Share of Flights Arriving 15+ Minutes Late by Month', 'Share of Flights Cancelled by Month']
colors =['darkred', 'navy']

fig = plt.figure(figsize=(12, 8))

ax1 = fig.add_subplot(2, 1, 1)
ax1.plot(monthly_flights['year_month'], monthly_flights['late_rate'], marker='o')
ax1.set_title('Monthly Flight Delay Rate')
ax1.set_ylabel('Percent of Flights (%)')
ax1.grid(True)

ax2 = fig.add_subplot(2, 1, 2, sharex=ax1)
ax2.plot(monthly_flights['year_month'], monthly_flights['cancel_rate'], marker='o')
ax2.set_title('Monthly Flight Cancellation Rate')
ax2.set_ylabel('Percent of Flights (%)')
ax2.set_xlabel('Month')
ax2.grid(True)

plt.tight_layout()
plt.show()
```

![](readme_files/figure-commonmark/cell-13-output-1.png)

![](readme_files/figure-commonmark/cell-13-output-2.png)

This code used to examine how late arrivals and cancellations changed
from month to month. I grouped the completed flights by year and month
and used `agg()` to get the number of flights and the average of
`arr_del15`, which equals the share of flights that were late because
the column is 0 or 1. I calculated the cancellation rate from the full
dataset, since cancelled flights are not in `completed` and used
`pd.merge()` to put the two summaries side by side. I then used a for
loop with `zip()` to make a line chart for each measure.

The results show a clear seasonal pattern that repeated across both
years. Late arrivals peaked in the summer, reaching above 28% in July
2025 and above 28% in July 2026, and the lowest month was September 2025
at about 16%. There was also a second spike in December 2025 at around
27%. Cancellations followed a different pattern and were highest in the
winter, at about 5% in January 2026 and 3% in Janaury 2025, compared
with about 1% or less in April, May, September and October. These
results suggest that summer is the riskiest time for delays while winter
is the riskiest time for outright cancellations, which makes sense due
to snow and other wintery cold conditions.

## Question 2: Which airlines have the highest rate of late arrivals?

``` python
airline_late = completed_trips.groupby('airline').agg({'arr_del15': ['count', 'mean']}).reset_index()
airline_late.columns = ['airline', 'flights', 'late_rate']

airline_late['late_rate'] = airline_late['late_rate'] * 100

airline_late = airline_late.sort_values('late_rate')

airline_late
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | airline   | flights | late_rate |
|-----|-----------|---------|-----------|
| 6   | Hawaiian  | 3398    | 17.274868 |
| 3   | Delta     | 72001   | 19.755281 |
| 4   | Envoy     | 21465   | 20.442581 |
| 9   | Republic  | 24129   | 21.086659 |
| 13  | United    | 57007   | 21.188626 |
| 10  | SkyWest   | 59453   | 21.315998 |
| 0   | Alaska    | 19993   | 21.822638 |
| 11  | Southwest | 97445   | 23.154600 |
| 12  | Spirit    | 10028   | 23.932988 |
| 2   | American  | 68275   | 26.186745 |
| 1   | Allegiant | 9165    | 26.557556 |
| 7   | JetBlue   | 16373   | 26.916265 |
| 8   | PSA       | 16501   | 27.846797 |
| 5   | Frontier  | 14403   | 27.938624 |

</div>

``` python
overall_rate = completed_trips['arr_del15'].mean() * 100

airline_late.loc[airline_late['late_rate'].idxmin()]
airline_late.loc[airline_late['late_rate'].idxmax()]
```

    airline      Frontier 
    flights          14403
    late_rate    27.938624
    Name: 5, dtype: object

``` python
plt.figure(figsize=(12, 6))
plt.barh(airline_late['airline'], airline_late['late_rate'], color='steelblue')
plt.title('Share of Flights Arriving 15+ Minutes Late, by Airline')
plt.xlabel('Late Arrivals (%)')
plt.ylabel('Airline')
plt.legend()
plt.show()
```

![](readme_files/figure-commonmark/cell-16-output-1.png)

This code was used to compare airlines on how often their flights arrive
late, I grouped the completed flights by airline and used `agg()` to
count the flights and calculate the late arrival share. I sorted the
results and made a horizontal bar chart.

The results show a wide spread between airlines. Frontier and PSA had
the highest late arrival rates (25% or higher), followed by JetBlue,
Allegiant, Hawaiian. Delta Airlines had the lowest just under 20%. One
thing to note is that Hawaiian Airlines only had about 3,400 flights in
this sample, compared to 97,000 for Southwest, so it’s rate is based on
far fewer flights.

## Question 3: Which origin airports have the worst depature delays?

``` python
airport_delays = completed_trips.groupby('origin').agg({'dep_delay': ['count', 'mean'], 'arr_del15': 'mean'}).reset_index()

airport_delays.columns = ['origin', 'flights', 'avg_dep_delay', 'late_rate']

airport_delays = airport_delays.query('flights >=2000')

airport_delays = airport_delays.sort_values('avg_dep_delay', ascending=False).head(10)

airport_delays = pd.merge(
    left = airport_delays,
    right = airports[['origin', 'airport_name']],
    on = 'origin',
    how = 'left'
)
airport_delays.round(2)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | origin | flights | avg_dep_delay | late_rate | airport_name |
|----|----|----|----|----|----|
| 0 | ORD | 23653 | 19.94 | 0.28 | Chicago O'Hare International Airport |
| 1 | DFW | 21606 | 19.21 | 0.29 | Dallas Fort Worth International Airport |
| 2 | DCA | 9694 | 19.17 | 0.28 | Ronald Reagan Washington National Airport |
| 3 | PBI | 2030 | 18.84 | 0.27 | President Donald J. Trump International Airport |
| 4 | FLL | 6204 | 17.59 | 0.27 | Fort Lauderdale Hollywood International Airport |
| 5 | MIA | 7877 | 16.76 | 0.26 | Miami International Airport |
| 6 | BWI | 6567 | 16.62 | 0.24 | Baltimore/Washington International Thurgood Ma... |
| 7 | PHL | 6839 | 16.58 | 0.25 | Philadelphia International Airport |
| 8 | AUS | 6094 | 16.40 | 0.23 | Austin Bergstrom International Airport |
| 9 | DEN | 22452 | 16.38 | 0.26 | Denver International Airport |

</div>

``` python
plt.figure(figsize=(12, 6))

plt.barh(airport_delays['origin'], airport_delays['avg_dep_delay'], color='darkorange')
plt.title('Average Departure Delay by Origin Airport (Top 10, Airports with 2,000+ Flights)')
plt.xlabel('Average Departure Delay (Minutes)')
plt.ylabel('Airport')
plt.show()
```

![](readme_files/figure-commonmark/cell-18-output-1.png)

The code was used to find the airports with the longest average
departure delays. I grouped the completed flights by origin airport and
used `agg()` to get the number of flights, the average departure delay,
and the late arrival rate. I then used `query()` to keep only airports
with at least 2,0000 flights. This filter matters because smaller
airports with a few hundred flights can have an extreme average from
just a handful of bad days. Finally, I used a left join to bring the
full airport names back on and made a horizontal bar chart.

The results show that Chicago O’Hare (ORD) had the longest average
departure delay at about 20 minutes, followed by Dallas/Fort Worth (DFW)
and Washington Regan (DCA) at 19 minutes.

## Question 4: How do late arrivals vary by day of the week and time of day?

``` python
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

daytime = completed_trips[completed_trips['sched_hour'].isin(range(5, 24))]

day_hour = daytime.pivot_table(
    index = 'weekday',
    columns = 'sched_hour',
    values = 'arr_del15',
    aggfunc = 'mean'
)
day_hour = day_hour.reindex(day_order) * 100

day_hour.round(1)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

| sched_hour | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| weekday |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Monday | 9.7 | 11.2 | 15.2 | 17.0 | 17.6 | 19.1 | 21.2 | 24.6 | 27.2 | 29.1 | 30.2 | 32.4 | 31.9 | 33.5 | 32.9 | 34.0 | 31.0 | 32.6 | 20.1 |
| Tuesday | 8.4 | 8.8 | 11.1 | 13.5 | 13.8 | 14.7 | 17.0 | 18.1 | 19.4 | 21.6 | 23.4 | 25.6 | 26.2 | 25.5 | 26.8 | 25.9 | 23.9 | 24.3 | 14.8 |
| Wednesday | 8.8 | 8.7 | 10.8 | 11.9 | 13.9 | 15.9 | 17.7 | 17.5 | 19.1 | 24.2 | 23.6 | 27.4 | 27.2 | 28.9 | 29.9 | 27.9 | 25.5 | 22.9 | 13.7 |
| Thursday | 7.7 | 9.8 | 11.4 | 14.4 | 15.9 | 18.0 | 19.9 | 22.5 | 24.5 | 27.5 | 31.1 | 33.6 | 33.5 | 35.8 | 34.9 | 35.8 | 30.5 | 30.4 | 22.5 |
| Friday | 6.9 | 9.7 | 12.8 | 15.0 | 17.3 | 19.3 | 20.2 | 24.2 | 25.5 | 28.6 | 30.2 | 31.8 | 34.5 | 34.0 | 33.5 | 35.2 | 29.2 | 32.1 | 25.5 |
| Saturday | 9.1 | 11.0 | 13.2 | 15.7 | 17.3 | 18.9 | 20.5 | 21.6 | 22.7 | 23.8 | 26.7 | 28.1 | 29.3 | 30.2 | 30.2 | 29.9 | 27.0 | 27.8 | 18.2 |
| Sunday | 9.3 | 11.0 | 13.8 | 15.0 | 16.5 | 20.2 | 22.6 | 25.3 | 26.9 | 31.1 | 33.9 | 34.7 | 35.5 | 37.1 | 38.8 | 40.1 | 37.1 | 37.1 | 26.6 |

</div>

``` python
plt.figure(figsize=(14, 6))

sns.heatmap(day_hour, cmap='Reds', cbar_kws={'label': 'Late Arrivals (%)'})

plt.title('Share of Flights Arriving Late by Day of Week and Scheduled Departure Hour')
plt.xlabel('Scheduled Departure Hour (24-hour clock)')
plt.ylabel('Day of Week')
plt.show()
```

![](readme_files/figure-commonmark/cell-20-output-1.png)

``` python
weekday_late = completed_trips.groupby('weekday').agg({'arr_del15': 'mean'})
(weekday_late.reindex(day_order) * 100).round(1)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|           | arr_del15 |
|-----------|-----------|
| weekday   |           |
| Monday    | 24.6      |
| Tuesday   | 18.8      |
| Wednesday | 19.6      |
| Thursday  | 23.8      |
| Friday    | 24.0      |
| Saturday  | 21.8      |
| Sunday    | 26.4      |

</div>

For this question, I chose a heatmap becuase it lets me compare two
thongs at once, the day of the week and the hour of the day, in a single
visulization. The darker shade of red represent a higher share of late
arrivals. I used `isin()` to limit the chart of flights scheduled
between 5 AM and 11 PM becuase most flights happen during those hours. I
used `pivot_table()` to reshape the data into a grid where each row is a
day and each column is an hour.

The heatmap shows that the time of day matters much more than day of the
week. Flights scheduled for 5 AM were late only about 10% of the time
and the share climbs steadily throughout the day to about 30% for
flights scheduled around 8 PM. Sunday had the highest late rate,
specifically aroudn 8 PM with about 40% of flights arriving late and the
best day was Friday at 5 AM.

## Conclusion

As previously mentioned, This project analyzed a sample of 500,000 U.S.
domestic flights between January 2025 and August 2026, focusing on late
arrivals, cancellations, airlines, airports and timing. About 22.8% of
completed flights arrived at least 15 minutes late. Late arrivals peaked
in the summer and in December, while cancellations peaked in January.
Frontier and PSA had the highest late-arrival rates and Hawaiian and
Delta had the lowest. Chicago O’Hare, Dallas/Fort Worth, and Washington
Reagan had the longest average departure delays among large airports.
Time of day was the strongest pattern, with early-morning flights rarely
late and evening flights late about a third of the time.

Overall, these findings show that delays are concentrated in certain
seasons, airlines, and times of day. A traveler who wants to avoid
delays should favor early-morning departures and avoid summer evenings,
and an airline trying to improve should focus on keeping the first
flights of the day on time since delays carry forward. One limit of this
analysis is that it uses a sample of the full dataset and does not
include factors such as weather conditions or aircraft type (only
assumptions on weather), so the patterns should be treated as
descriptive rather than as proof of what causes delays.
