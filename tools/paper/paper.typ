// The Python exporter substitutes the two short title strings.
#let ink = rgb("#172c40")
#let sub = rgb("#40586a")
#let accent = rgb("#006761")
#let rule = rgb("#a4b9c3")
#let sans = ("DejaVu Sans", "Noto Sans CJK SC")
#let serif = ("Libertinus Serif", "Noto Serif CJK SC")
#let small = ("DejaVu Sans", "Noto Sans CJK SC")
#let linehead = [多 GPU 增量可见性维护方法]
#set document(title: [@@TITLE@@])
#set page(paper: "a4", margin: (x: 21mm,top:21mm,bottom:21mm),
 header: context [
    #set text(size:8.6pt,font:sans,fill:sub)
    #linehead #h(1fr) #text(fill:accent)[@@LABEL@@]
    #v(-4pt)
    #line(length:100%,stroke:.5pt+rule)
 ],footer: context [
    #line(length:100%,stroke:.4pt+rule)
    #v(-3.2pt)
    #align(right)[#text(font:sans,size:9pt,fill:sub)[#counter(page).display("1") / #counter(page).final().first()]]
 ])
#set text(size:10.4pt,font:serif,fill:ink,lang:"zh",region:"CN",hyphenate:false)
#set par(justify:true,leading:.67em,spacing:.80em)
#set list(indent:.2em,body-indent:.55em,spacing:.55em)
#set enum(indent:.2em,body-indent:.45em,spacing:.55em)
#set block(spacing:.8em)
#show link: set text(fill:accent)
#show strong: it => text(font:sans,weight:650,stroke:0.16pt+ink,fill:ink,it.body)
#show raw: set text(font:("DejaVu Sans Mono","Noto Sans CJK SC"),size:8.55pt,fill:sub)
#show raw.where(block:true): it => block(width:100%,fill:rgb("#f3f7f9"),inset:(x:9pt,y:7pt),
  stroke:(left:1.55pt+accent),breakable:false)[#set par(justify:false,leading:.57em);#it]
#show heading.where(level:1): it => block(width:100%,above:1em,below:1.35em,sticky:true)[
   #set par(justify:false,leading:.65em)
   #align(center)[#text(size:16.5pt,font:sans,stroke:0.42pt+ink,weight:650)[#it.body]]
]
#show heading.where(level:2): it => block(width:100%,above:1.22em,below:.78em,sticky:true)[
   #set par(justify:false)
   #text(size:13.6pt,font:sans,fill:ink,weight:660,stroke:.31pt+ink)[#it.body]
]
#show heading.where(level:3): it => block(width:100%,above:1.06em,below:.63em,sticky:true)[
   #set par(justify:false)
   #text(size:11.5pt,font:sans,fill:accent,weight:600,stroke:.2pt+accent)[#it.body]
]
#show math.equation.where(block:true): set block(above:.8em,below:.8em)
#set table(inset:(x:3pt,y:3.75pt),stroke:none,
 fill:(x,y)=>if y==0 {rgb("#dfebef")} else if calc.even(y){rgb("#f4f7f9")} else {white})
#let tab(size,body)=block(width:100%,breakable:false,above:5pt,below:8pt)[
 #set par(justify:false,leading:.44em,spacing:.52em)
 #set text(font:small,size:size)
 #show raw: set text(size:.95em)
 #body
]
#let tcap(body)=block(width:100%,sticky:true,above:8pt,below:4pt)[
 #set text(size:9.12pt,fill:sub)
 #set par(leading:.55em)
 #body
]
#let illustration(path,w,caption)=block(width:100%,breakable:false,above:8pt,below:9pt)[
 #align(center)[#image(path,width:w)]
 #v(-.1em)
 #set text(size:9.12pt,fill:sub)
 #set par(leading:.55em)
 #caption
]
#let refitem(body)=block(breakable:false,above:3.4pt,below:3.4pt)[
 #set par(leading:.45em,justify:false)
 #set text(size:9.15pt,lang:"en")
 #body
]
