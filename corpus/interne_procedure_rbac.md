doc_id: interne_procedure_rbac
classification: internal
roles_allowed: helpdesk,tax_advisor,fiod_investigator
wet: Interne Procedure

# Interne Procedure Toegangsniveaus Kennisbank

## Artikel Classificatieniveaus

### Lid 1

De kennisbank kent vier classificatieniveaus: public (voor burgers en
helpdeskmedewerkers), internal (voor medewerkers met een dienstverband),
confidential (voor bevoegde belastingadviseurs) en fiod_secret (uitsluitend
voor rechercheurs van de FIOD in het kader van een lopend strafrechtelijk
onderzoek).

### Lid 2

Elke medewerker krijgt bij indiensttreding een rol toegewezen: helpdesk,
tax_advisor of fiod_investigator. Een rol geeft toegang tot alle documenten
op of onder het eigen classificatieniveau; hogere niveaus blijven
ontoegankelijk, ook als de zoekterm inhoudelijk overeenkomt.

### Lid 3

Toegangscontrole wordt afgedwongen op het niveau van de zoekopdracht zelf:
een document met een classificatie boven het toegestane niveau van de
gebruiker mag nooit in de resultatenlijst verschijnen, ook niet als
"geen resultaat gevonden" informatie geeft over het bestaan van dat
document.
