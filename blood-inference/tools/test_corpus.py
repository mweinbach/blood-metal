"""Additional authored teacher-forced contexts for text-only PTQ validation.

Keep independent of the activation calibration prompts. Preserve whitespace
and case boundaries. These are regression probes, not a standardized benchmark.
"""
import json
from math import gcd


def validation_texts():
    yield "fiction", """The first bus left Larch Street only on days when the harbor was open. In winter, fog often kept it closed until noon. Everyone on our side of the hill carried two timetables, one on a small square of blue paper and the other on a large sheet of yellow. Every morning my aunt folded one of the two and put it under the sugar bowl. If I saw blue as I came downstairs I could sit for ten minutes and eat my breakfast. On yellow mornings I had to run.
After she moved to the city, I asked her how she'd always known what the harbor master would decide. She laughed. Her bedroom faced the water, mine faced the road. From the window above her sewing table she could count the lamps on the old wooden pier. If she could see all seven, I had time for breakfast. If a single one was missing, she left the yellow schedule and a piece of fruit. I still count them when I go home. There are only five now, and the bus has been replaced by a train."""
    yield "technical_edit", """The following paragraph describes an experiment in recording the motion of a spring. Rewrite it as two short paragraphs. Keep the measurements and explain what a change in slope means.
We attached a small square of graph paper to the back of the stand. One student held a ruler next to the paper while another recorded the position of the metal clip. We added a 20 g mass every 15 seconds until the load reached 160 g. At greater loads the pointer stopped returning to zero, so we limited the test to these eight intervals. The trace was approximately straight, with an extension of 4.2 mm for each additional mass. A steeper line would represent a larger extension for the same applied force. During the first trial a student moved the ruler and we had to record the positions again.
Revised text:
The students fixed graph paper behind the spring and used a ruler to measure how far the clip moved. Every 15 seconds they added 20 g. They stopped at 160 g because heavier loads prevented the pointer from returning to zero.
Each additional 20 g stretched the spring by about 4.2 mm. A steeper slope would mean that the spring stretched farther under the same increase in force."""
    yield "python", '''from collections.abc import Iterable
from dataclasses import dataclass

@dataclass(frozen=True)
class Span:
    start: int
    stop: int

    def __post_init__(self):
        if self.start >= self.stop:
            raise ValueError("the half-open interval must be nonempty")


def coalesce(spans: Iterable[Span]) -> list[Span]:
    """Combine touching and overlapping spans without modifying the source."""
    result = []
    for current in sorted(spans, key=lambda z: (z.start, z.stop)):
        if result and current.start <= result[-1].stop:
            left = result.pop()
            current = Span(left.start, max(left.stop, current.stop))
        result.append(current)
    return result


def test_unsorted():
    spans = [Span(10, 11), Span(5, 10), Span(-2, 0), Span(6, 8)]
    assert coalesce(spans) == [Span(-2, 0), Span(5, 11)]
    assert spans[0].start == 10
    assert coalesce([]) == []
'''
    yield "swift", """import Foundation

struct Sample: Codable, Sendable {
    let station: String
    let time: Date
    let degrees: Double
}

actor Recorder {
    private var latest: [String: Sample] = [:]

    func record(_ sample: Sample) {
        if let old = latest[sample.station], old.time >= sample.time {
            return
        }
        latest[sample.station] = sample
    }

    func readings(above threshold: Double) -> [Sample] {
        latest.values
            .filter { $0.degrees > threshold }
            .sorted { $0.station < $1.station }
    }
}

let reader = Recorder()
await reader.record(Sample(station: "Meadow", time: Date(), degrees: 17.1))
let warmStations = await reader.readings(above: 16)
print(warmStations.map(\\.station))
"""
    yield "sql", """-- The day we received a return can differ from the sale date.
-- Compute revenue by sale month after subtracting all returned units.
WITH returned AS (
    SELECT line_id, SUM(quantity) AS credited
    FROM returns
    WHERE processed_at IS NOT NULL
    GROUP BY line_id
), adjusted AS (
    SELECT DATE_TRUNC('month', l.sold_at) AS month,
           l.department,
           (l.quantity - COALESCE(r.credited, 0)) * l.price AS net
    FROM lines AS l LEFT JOIN returned AS r ON r.line_id = l.id
)
SELECT month, department, SUM(net) AS net_sales,
       DENSE_RANK() OVER (PARTITION BY month ORDER BY SUM(net) DESC) AS monthly_rank
FROM adjusted
GROUP BY month, department
ORDER BY month, monthly_rank, department;"""
    yield "spanish", """¿Qué relación hay entre los nombres de las calles y la historia de una ciudad? A veces, el nombre recuerda un oficio que ya no se practica en la zona. En la calle de los Herreros hay una panadería, una librería y varias viviendas. No se ve ninguna fragua. Sin embargo, en los documentos del archivo municipal aparecen cuatro talleres y un patio común donde los vecinos dejaban los carros. Otros nombres señalan lugares que han cambiado de forma. La plaza del Estanque se construyó sobre una pequeña laguna que se secó hace más de un siglo. Para reconstruir el paisaje de aquella época conviene comparar los planos antiguos con los relatos de las personas que vivieron allí."""
    yield "japanese", """町の図書館では、古い地図と現在の地図を並べて見ることができる。昔の海岸線を指でたどっていくと、今は駅前の広場になっている場所に小さな港があったことがわかる。港から続いていた道は細い商店街として残っている。先週、子どもたちは地図を片手に長い坂道を歩き、坂の上にある公園で写真を撮った。教室に戻ると、写真を地図に貼り、変わったところと変わらないところを色鉛筆で書き込んだ。"""
    yield "arabic", """يبدأ يوم السوق قبل شروق الشمس بقليل. يرتب الباعة صناديق الفاكهة في صفوف قصيرة ويتركون ممرا واسعا بين الطاولات. تصل الشاحنات من القرى القريبة محملة بالطماطم والخيار والعنب، وفي الطرف الآخر من الساحة يفتح الخباز نافذته الصغيرة. سألت بائعا كيف يعرف الكمية التي يحتاج إليها كل أسبوع. أخرج دفترا من جيبه وأراني جدولا يسجل فيه ما بقي من كل صنف بعد إغلاق السوق. قال إن الأرقام تساعده، لكنه ينظر أيضا إلى حالة الطقس ومواعيد العطل المدرسية."""
    yield "cjk", """一份城市树木调查记录了每条街道上的树种、树龄和树冠面积。为了估计夏季人行道的遮阴比例，调查员需要在相同的时刻拍摄照片。只统计树木的数量可能产生误导：十棵刚种下的小树提供的阴影，可能还没有一棵成年树多。比较不同社区时，还要考虑道路的宽度、建筑物的朝向和行人的实际路线。
질문: 같은 장소를 여러 계절에 촬영하는 이유는 무엇인가요?
답변: 계절에 따라 잎의 양과 햇빛의 각도가 달라지기 때문입니다. 여러 시기의 사진을 비교하면 보행자가 실제로 이용할 수 있는 그늘이 어떻게 변하는지 알 수 있습니다."""
    yield "math_proof", """A row of squares is tiled with pieces of length one and two. Let a(n) count the arrangements for a row of length n, including one empty arrangement for n = 0. A row of length one has just one tiling. For each n at least two, separate the tilings by their last piece. Removing a one-square piece gives an arbitrary tiling of length n - 1. Removing a two-square piece gives a tiling of length n - 2. Both operations are reversible and the two classes have no elements in common. This proves a(n) = a(n - 1) + a(n - 2). The values for lengths 0 through 8 are 1, 1, 2, 3, 5, 8, 13, 21 and 34. If the pieces of length two come in two colors, the second term in the recurrence is multiplied by two."""
    yield "numerical", "Reduce each fraction to lowest terms.\n"+"".join(
        f"{a}/{b} = {a//gcd(a,b)}/{b//gcd(a,b)}\n"
        for a,b in [(a*6,(a*7+11)*4) for a in range(13,74,3)])
    records=[dict(name=name,unit="mL",batch=f"M{43+i:03d}",levels=[181+2*i,221-i,207+i%4],
                  checked=bool(i%2)) for i,name in enumerate(
                      ["Iris","Lilac","Juniper","Maple","Reed","Pine","Bay","Sage","Birch"])]
    yield "json_records", json.dumps({"lot":"North", "bottles":records}, separators=(',',':'))
    yield "csv", "id,date,city,passengers,minutes,platform\n"+"".join(
        f"{2075+i},2026-04-{i+1:02d},{['Leeds','Bristol','Oxford','York'][i%4]},{7*i%59+3},{32+i%7},{i%8+1}\n"
        for i in range(17))
    yield "dialogue", """Visitor: Is the workshop open on Saturday mornings?
Staff: Yes, we open at ten. The last class finishes at twelve thirty, and we close at one.
Visitor: Two people in our group use a wheelchair. Can everyone enter through the same door?
Staff: The garden entrance is level and leads straight to the main room. The front entrance has three steps.
Visitor: Do we need to book the pottery wheels separately, or are they included in the class?
Staff: Each place in the introductory class comes with a wheel and a set of tools. We can adjust the height of the two wheels by the windows. I'll put those aside for your group.
Visitor: Thank you. We can arrive fifteen minutes early if that helps.
Staff: Please do. That will give us time to check the height together and set out the clay."""
    yield "extract", """Extract the order number, the affected item and the customer's requested remedy as a JSON object. If there is more than one remedy, preserve the order of preference.
Subject: Part of order SD-7382 arrived early
I was very pleased to find my parcel waiting this morning. The two mugs and the small jug were well packed. Unfortunately the blue saucer has a crack that runs all the way to its rim. If the matching pattern is still in stock, could you send a replacement with the second parcel? If the pattern has sold out, a refund for just that piece would be fine. I won't be at home on Friday. Thanks for your help.
{"order":"SD-7382","item":"blue saucer","remedies":["send a matching replacement with the second parcel","refund the saucer if sold out"]}"""
    yield "algebra", """Compute the slope of the straight line through P = (-4, 7) and Q = (8, -2). Use the difference between the y coordinates in the same order as the difference between the x coordinates. The slope is (-2 - 7) / (8 - (-4)) = -9/12 = -3/4. Substituting into y = mx + b gives 7 = 3 + b, hence b = 4. Substituting Q into y = -3x/4 + 4 gives -2, so both points satisfy the equation. A perpendicular line has slope 4/3 since the product of the two slopes is -1."""
    yield "notes", """# Field notes / Tuesday

- 06:40  An adult owl landed in the willow by the footbridge.
- 06:55  Two smaller birds began calling from the hedge. They moved to the south side of the pond when the sun reached the reeds.
- 07:18  A patch of morning mist was still visible above the deepest part of the water.
- 08:02  The path around the north gate was briefly closed for a delivery.

## Questions to investigate

1. Does the footbridge carry more people before or after seven on weekdays?
2. Are the small birds nesting in the hedge or are they only stopping there to feed?
3. Where is the best place to count visitors without standing in the path?
"""
    yield "unicode_norm", ("A display name can contain both a plain letter and combining marks. "
        "The strings café, cafe\u0301, and CAFÉ can look similar on screen while occupying different numbers "
        "of bytes. Compare Zürich with Zu\u0308rich, and São Paulo with Sa\u0303o Paulo. A renderer must keep "
        "a joined emoji like 👩🏼‍🔬, a flag like 🇯🇵, or the keycap 7️⃣ together even when it receives only a few "
        "UTF-8 bytes at a time. Lines separated by CRLF\r\nneed special care.\n")
