\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{pai2r}[2026/09/29 PAI2R journal class]

\newif\ifPAIsubmission
\newif\ifPAIfinal
\newif\ifPAIshort
\newif\ifPAIfull

\DeclareOption{submission}{\PAIsubmissiontrue\PAIfinalfalse}
\DeclareOption{final}{\PAIfinaltrue\PAIsubmissionfalse}
\DeclareOption{shortpaper}{\PAIshorttrue\PAIfullfalse}
\DeclareOption{fullpaper}{\PAIfulltrue\PAIshortfalse}
\ExecuteOptions{submission,shortpaper}
\ProcessOptions\relax

\LoadClass[10pt,a4paper,twocolumn]{article}

\RequirePackage[T1]{fontenc}
\RequirePackage[utf8]{inputenc}
\RequirePackage{lmodern}
\RequirePackage{tgadventor}
\RequirePackage{microtype}
\RequirePackage{geometry}
\RequirePackage{xcolor}
\RequirePackage{graphicx}
\RequirePackage{amsmath,amssymb}
\RequirePackage{booktabs}
\RequirePackage{enumitem}
\RequirePackage{titlesec}
\RequirePackage{fancyhdr}
\RequirePackage{url}
\RequirePackage[hidelinks]{hyperref}
\RequirePackage{caption}
\RequirePackage{etoolbox}

\geometry{top=18mm,bottom=18mm,left=16mm,right=16mm,columnsep=6.5mm}
\setlength{\columnsep}{6.5mm}
\setlength{\parindent}{1em}
\setlength{\parskip}{0pt}
\setlist{nosep,leftmargin=*}

\definecolor{paiNavy}{HTML}{0B2D5B}
\definecolor{paiBlue}{HTML}{2563EB}
\definecolor{paiGray}{HTML}{E5E7EB}
\definecolor{paiTextGray}{HTML}{5B6472}

% Journal identity: intentionally restricted to the masthead/wordmark.
\newcommand{\PAIwordmark}{%
  {\fontfamily{qag}\selectfont\bfseries\fontsize{24}{24}\selectfont\color{paiNavy}%
   PAI\raisebox{0.64ex}{\fontsize{12}{12}\selectfont\color{paiBlue}2}R}%
}

\newcommand{\journalname}{Papers in Artificial Intelligence at INSA Rouen}
\newcommand{\volumeinfo}{2026--2027}
\newcommand{\issueinfo}{Advanced Deep Learning}
\newcommand{\issueindex}{1}
\newcommand{\articleid}{DLA-2027-01}
\newcommand{\papertype}{Short Paper}
\newcommand{\courseinfo}{Advanced Deep Learning}
\newcommand{\affiliationtext}{INSA Rouen Normandie}
\newcommand{\emailtext}{}
\newcommand{\codeurl}{}
\newcommand{\dataurl}{}

\newcommand{\volume}[1]{\renewcommand{\volumeinfo}{#1}}
\newcommand{\issue}[2]{\renewcommand{\issueindex}{#1}\renewcommand{\issueinfo}{#2}}
\newcommand{\articleID}[1]{\renewcommand{\articleid}{#1}}
\newcommand{\paperType}[1]{\renewcommand{\papertype}{#1}}
\newcommand{\course}[1]{\renewcommand{\courseinfo}{#1}}
\newcommand{\affiliation}[1]{\renewcommand{\affiliationtext}{#1}}
\newcommand{\emails}[1]{\renewcommand{\emailtext}{#1}}
\newcommand{\code}[1]{\renewcommand{\codeurl}{#1}}
\newcommand{\data}[1]{\renewcommand{\dataurl}{#1}}

\ifPAIshort\renewcommand{\papertype}{Short Paper}\fi
\ifPAIfull\renewcommand{\papertype}{Full Paper}\fi

\titleformat{\section}
  {\bfseries\large\color{paiNavy}}{\thesection}{0.55em}{}
\titleformat{\subsection}
  {\bfseries\normalsize\color{paiNavy}}{\thesubsection}{0.5em}{}
\titleformat{\subsubsection}
  {\bfseries\normalsize}{\thesubsubsection}{0.5em}{}
\titlespacing*{\section}{0pt}{1.25ex plus .2ex}{0.55ex}
\titlespacing*{\subsection}{0pt}{1.0ex plus .2ex}{0.4ex}
\captionsetup{font=small,labelfont=bf}

\makeatletter
\newcommand{\pai@headerblock}{%
  \noindent
  \begin{minipage}[t]{0.46\textwidth}
    \PAIwordmark\\[-1pt]
    {\fontfamily{qag}\selectfont\footnotesize\color{paiTextGray}\journalname}
  \end{minipage}%
  \hfill
  \begin{minipage}[t]{0.47\textwidth}
    \raggedleft\sffamily\footnotesize\color{paiTextGray}
    \ifPAIsubmission
      Submission manuscript\\
      \courseinfo\\
      Academic year \volumeinfo
    \else
      Volume \volumeinfo, Issue \issueindex\\
      \issueinfo\\
      Article ID: \articleid
    \fi
  \end{minipage}
  \par\vspace{4pt}
  {\color{paiNavy}\hrule height 0.8pt}
  \vspace{10pt}
}

\renewcommand{\maketitle}{%
  \twocolumn[{%
    \begin{@twocolumnfalse}
      \pai@headerblock
      {\raggedright\bfseries\fontsize{18}{21}\selectfont\color{paiNavy}\@title\par}
      \vspace{6pt}
      {\raggedright\normalsize\@author\par}
      \vspace{2pt}
      {\raggedright\small\affiliationtext\par}
      \ifdefempty{\emailtext}{}{%
        {\raggedright\footnotesize\ttfamily\color{paiTextGray}\emailtext\par}}
      \vspace{6pt}
      {\fontfamily{qag}\selectfont\footnotesize\bfseries\color{paiBlue}\papertype}
      \ifPAIsubmission
        \hfill{\sffamily\footnotesize\color{paiTextGray}For evaluation only - not yet published}
      \fi
      \par\vspace{9pt}
    \end{@twocolumnfalse}
  }]
}
\makeatother

\newenvironment{paiabstract}
{\vspace{-1pt}\noindent{\bfseries\color{paiNavy}Abstract}\par\small\vspace{2pt}}
{\par\vspace{5pt}}

\newcommand{\keywords}[1]{%
  \noindent{\small\textbf{Keywords:} #1}\par\vspace{6pt}}

\newcommand{\reproducibility}{\section*{Reproducibility Statement}}

\newcommand{\paperlinks}{%
  \par\medskip
  \noindent{\small\bfseries\color{paiNavy}Research artefacts}\par
  \small
  \ifdefempty{\codeurl}{}{Code: \url{\codeurl}\\}
  \ifdefempty{\dataurl}{}{Data: \url{\dataurl}\\}
}

\pagestyle{fancy}
\fancyhf{}
\fancyfoot[C]{\sffamily\footnotesize\color{paiTextGray}\thepage}
\renewcommand{\headrulewidth}{0pt}
\renewcommand{\footrulewidth}{0pt}

\endinput
